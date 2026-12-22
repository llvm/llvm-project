// RUN: llvm-mc -triple x86_64 --show-encoding %s | FileCheck %s

// CHECK: vpinterleavehb %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x68,0xf4]
          vpinterleavehb %xmm28, %xmm29, %xmm30

// CHECK: vpinterleavehb %ymm28, %ymm29, %ymm30
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x68,0xf4]
          vpinterleavehb %ymm28, %ymm29, %ymm30

// CHECK: vpinterleavehb %zmm28, %zmm29, %zmm30
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x68,0xf4]
          vpinterleavehb %zmm28, %zmm29, %zmm30

// CHECK: vpinterleavehb  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x68,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehb  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}

// CHECK: vpinterleavehb  (%r9), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x68,0x31]
          vpinterleavehb  (%r9), %xmm29, %xmm30

// CHECK: vpinterleavehb  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x68,0x71,0x7f]
          vpinterleavehb  2032(%rcx), %xmm29, %xmm30

// CHECK: vpinterleavehb  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x68,0x72,0x80]
          vpinterleavehb  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}

// CHECK: vpinterleavehb  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x68,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehb  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}

// CHECK: vpinterleavehb  (%r9), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x68,0x31]
          vpinterleavehb  (%r9), %ymm29, %ymm30

// CHECK: vpinterleavehb  4064(%rcx), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x68,0x71,0x7f]
          vpinterleavehb  4064(%rcx), %ymm29, %ymm30

// CHECK: vpinterleavehb  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x68,0x72,0x80]
          vpinterleavehb  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}

// CHECK: vpinterleavehb  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x68,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehb  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}

// CHECK: vpinterleavehb  (%r9), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x68,0x31]
          vpinterleavehb  (%r9), %zmm29, %zmm30

// CHECK: vpinterleavehb  8128(%rcx), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x68,0x71,0x7f]
          vpinterleavehb  8128(%rcx), %zmm29, %zmm30

// CHECK: vpinterleavehb  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x68,0x72,0x80]
          vpinterleavehb  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}

// CHECK: vpinterleavelb %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x60,0xf4]
          vpinterleavelb %xmm28, %xmm29, %xmm30

// CHECK: vpinterleavelb %ymm28, %ymm29, %ymm30
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x60,0xf4]
          vpinterleavelb %ymm28, %ymm29, %ymm30

// CHECK: vpinterleavelb %zmm28, %zmm29, %zmm30
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x60,0xf4]
          vpinterleavelb %zmm28, %zmm29, %zmm30

// CHECK: vpinterleavelb  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x60,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelb  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}

// CHECK: vpinterleavelb  (%r9), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x60,0x31]
          vpinterleavelb  (%r9), %xmm29, %xmm30

// CHECK: vpinterleavelb  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x60,0x71,0x7f]
          vpinterleavelb  2032(%rcx), %xmm29, %xmm30

// CHECK: vpinterleavelb  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x60,0x72,0x80]
          vpinterleavelb  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}

// CHECK: vpinterleavelb  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x60,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelb  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}

// CHECK: vpinterleavelb  (%r9), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x60,0x31]
          vpinterleavelb  (%r9), %ymm29, %ymm30

// CHECK: vpinterleavelb  4064(%rcx), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x60,0x71,0x7f]
          vpinterleavelb  4064(%rcx), %ymm29, %ymm30

// CHECK: vpinterleavelb  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x60,0x72,0x80]
          vpinterleavelb  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}

// CHECK: vpinterleavelb  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x60,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelb  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}

// CHECK: vpinterleavelb  (%r9), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x60,0x31]
          vpinterleavelb  (%r9), %zmm29, %zmm30

// CHECK: vpinterleavelb  8128(%rcx), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x60,0x71,0x7f]
          vpinterleavelb  8128(%rcx), %zmm29, %zmm30

// CHECK: vpinterleavelb  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x60,0x72,0x80]
          vpinterleavelb  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}

// CHECK: vpinterleavehw %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x69,0xf4]
          vpinterleavehw %xmm28, %xmm29, %xmm30

// CHECK: vpinterleavehw %ymm28, %ymm29, %ymm30
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x69,0xf4]
          vpinterleavehw %ymm28, %ymm29, %ymm30

// CHECK: vpinterleavehw %zmm28, %zmm29, %zmm30
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x69,0xf4]
          vpinterleavehw %zmm28, %zmm29, %zmm30

// CHECK: vpinterleavehw  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x69,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehw  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}

// CHECK: vpinterleavehw  (%r9), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x69,0x31]
          vpinterleavehw  (%r9), %xmm29, %xmm30

// CHECK: vpinterleavehw  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x69,0x71,0x7f]
          vpinterleavehw  2032(%rcx), %xmm29, %xmm30

// CHECK: vpinterleavehw  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x69,0x72,0x80]
          vpinterleavehw  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}

// CHECK: vpinterleavehw  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x69,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehw  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}

// CHECK: vpinterleavehw  (%r9), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x69,0x31]
          vpinterleavehw  (%r9), %ymm29, %ymm30

// CHECK: vpinterleavehw  4064(%rcx), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x69,0x71,0x7f]
          vpinterleavehw  4064(%rcx), %ymm29, %ymm30

// CHECK: vpinterleavehw  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x69,0x72,0x80]
          vpinterleavehw  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}

// CHECK: vpinterleavehw  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x69,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehw  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}

// CHECK: vpinterleavehw  (%r9), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x69,0x31]
          vpinterleavehw  (%r9), %zmm29, %zmm30

// CHECK: vpinterleavehw  8128(%rcx), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x69,0x71,0x7f]
          vpinterleavehw  8128(%rcx), %zmm29, %zmm30

// CHECK: vpinterleavehw  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x69,0x72,0x80]
          vpinterleavehw  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}

// CHECK: vpinterleavelw %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x61,0xf4]
          vpinterleavelw %xmm28, %xmm29, %xmm30

// CHECK: vpinterleavelw %ymm28, %ymm29, %ymm30
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x61,0xf4]
          vpinterleavelw %ymm28, %ymm29, %ymm30

// CHECK: vpinterleavelw %zmm28, %zmm29, %zmm30
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x61,0xf4]
          vpinterleavelw %zmm28, %zmm29, %zmm30

// CHECK: vpinterleavelw  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x61,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelw  268435456(%rbp,%r14,8), %xmm29, %xmm30 {%k7}

// CHECK: vpinterleavelw  (%r9), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x61,0x31]
          vpinterleavelw  (%r9), %xmm29, %xmm30

// CHECK: vpinterleavelw  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x61,0x71,0x7f]
          vpinterleavelw  2032(%rcx), %xmm29, %xmm30

// CHECK: vpinterleavelw  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x61,0x72,0x80]
          vpinterleavelw  -2048(%rdx), %xmm29, %xmm30 {%k7} {z}

// CHECK: vpinterleavelw  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x61,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelw  268435456(%rbp,%r14,8), %ymm29, %ymm30 {%k7}

// CHECK: vpinterleavelw  (%r9), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x61,0x31]
          vpinterleavelw  (%r9), %ymm29, %ymm30

// CHECK: vpinterleavelw  4064(%rcx), %ymm29, %ymm30
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x61,0x71,0x7f]
          vpinterleavelw  4064(%rcx), %ymm29, %ymm30

// CHECK: vpinterleavelw  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x61,0x72,0x80]
          vpinterleavelw  -4096(%rdx), %ymm29, %ymm30 {%k7} {z}

// CHECK: vpinterleavelw  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x61,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelw  268435456(%rbp,%r14,8), %zmm29, %zmm30 {%k7}

// CHECK: vpinterleavelw  (%r9), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x61,0x31]
          vpinterleavelw  (%r9), %zmm29, %zmm30

// CHECK: vpinterleavelw  8128(%rcx), %zmm29, %zmm30
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x61,0x71,0x7f]
          vpinterleavelw  8128(%rcx), %zmm29, %zmm30

// CHECK: vpinterleavelw  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x61,0x72,0x80]
          vpinterleavelw  -8192(%rdx), %zmm29, %zmm30 {%k7} {z}
