// RUN: llvm-mc -triple x86_64 -mattr=+avx10.3 --show-encoding %s | FileCheck %s

// CHECK: vcvtbf162bf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8	%xmm2, %xmm6

// CHECK: vcvtbf162bf8	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x52,0xfe,0x09,0x74,0xf3]
          vcvtbf162bf8	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162bf8	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa2,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8x	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa2,0xfe,0x08,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8x	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162bf8x	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x42,0xfe,0x09,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8x	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162bf8x	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xfe,0x89,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8x	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162bf8	(%rip){1to8}, %xmm30
// CHECK: encoding: [0x62,0x62,0xfe,0x18,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8	(%rip){1to8}, %xmm30

// CHECK: vcvtbf162bf8	1024(%rcx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	1024(%rcx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162bf8	-256(%rdx){1to8}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xfe,0x99,0x74,0x42,0x80]
          vcvtbf162bf8	-256(%rdx){1to8}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162bf8	%ymm2, %xmm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0xf2]
          vcvtbf162bf8	%ymm2, %xmm6

// CHECK: vcvtbf162bf8	%ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x52,0xfe,0x29,0x74,0xf3]
          vcvtbf162bf8	%ymm11, %xmm14 {%k1}

// CHECK: vcvtbf162bf8	%ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa2,0xfe,0xa9,0x74,0xe1]
          vcvtbf162bf8	%ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8y	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa2,0xfe,0x28,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8y	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162bf8y	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x42,0xfe,0x29,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8y	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162bf8y	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xfe,0xa9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8y	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162bf8	(%rip){1to16}, %xmm30
// CHECK: encoding: [0x62,0x62,0xfe,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8	(%rip){1to16}, %xmm30

// CHECK: vcvtbf162bf8	1024(%rcx){1to16}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x39,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	1024(%rcx){1to16}, %xmm3 {%k1}

// CHECK: vcvtbf162bf8	-256(%rdx){1to16}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xfe,0xb9,0x74,0x42,0x80]
          vcvtbf162bf8	-256(%rdx){1to16}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162bf8	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8	%zmm2, %ymm6

// CHECK: vcvtbf162bf8	%zmm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x52,0xfe,0x49,0x74,0xf3]
          vcvtbf162bf8	%zmm11, %ymm14 {%k1}

// CHECK: vcvtbf162bf8	%zmm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa2,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8	%zmm17, %ymm20 {%k1} {z}

// CHECK: vcvtbf162bf8	268435456(%rbp,%r14,8), %ymm22
// CHECK: encoding: [0x62,0xa2,0xfe,0x48,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	268435456(%rbp,%r14,8), %ymm22

// CHECK: vcvtbf162bf8	291(%r8,%rax,4), %ymm25 {%k1}
// CHECK: encoding: [0x62,0x42,0xfe,0x49,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	291(%r8,%rax,4), %ymm25 {%k1}

// CHECK: vcvtbf162bf8	-512(,%rbp,2), %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xfe,0xc9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	-512(,%rbp,2), %ymm28 {%k1} {z}

// CHECK: vcvtbf162bf8	(%rip){1to32}, %ymm30
// CHECK: encoding: [0x62,0x62,0xfe,0x58,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8	(%rip){1to32}, %ymm30

// CHECK: vcvtbf162bf8	1024(%rcx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	1024(%rcx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162bf8	-256(%rdx){1to32}, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xfe,0xd9,0x74,0x42,0x80]
          vcvtbf162bf8	-256(%rdx){1to32}, %ymm8 {%k1} {z}

// CHECK: vcvtbf162bf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8s	%xmm2, %xmm6

// CHECK: vcvtbf162bf8s	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x74,0xf3]
          vcvtbf162bf8s	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162bf8s	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8s	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8sx	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8sx	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162bf8sx	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8sx	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162bf8sx	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8sx	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%rip){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8s	(%rip){1to8}, %xmm30

// CHECK: vcvtbf162bf8s	1024(%rcx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	1024(%rcx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162bf8s	-256(%rdx){1to8}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x74,0x42,0x80]
          vcvtbf162bf8s	-256(%rdx){1to8}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162bf8s	%ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0xf2]
          vcvtbf162bf8s	%ymm2, %xmm6

// CHECK: vcvtbf162bf8s	%ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x74,0xf3]
          vcvtbf162bf8s	%ymm11, %xmm14 {%k1}

// CHECK: vcvtbf162bf8s	%ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x74,0xe1]
          vcvtbf162bf8s	%ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8sy	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8sy	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162bf8sy	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8sy	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162bf8sy	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8sy	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%rip){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8s	(%rip){1to16}, %xmm30

// CHECK: vcvtbf162bf8s	1024(%rcx){1to16}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	1024(%rcx){1to16}, %xmm3 {%k1}

// CHECK: vcvtbf162bf8s	-256(%rdx){1to16}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x74,0x42,0x80]
          vcvtbf162bf8s	-256(%rdx){1to16}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162bf8s	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8s	%zmm2, %ymm6

// CHECK: vcvtbf162bf8s	%zmm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x74,0xf3]
          vcvtbf162bf8s	%zmm11, %ymm14 {%k1}

// CHECK: vcvtbf162bf8s	%zmm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8s	%zmm17, %ymm20 {%k1} {z}

// CHECK: vcvtbf162bf8s	268435456(%rbp,%r14,8), %ymm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	268435456(%rbp,%r14,8), %ymm22

// CHECK: vcvtbf162bf8s	291(%r8,%rax,4), %ymm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	291(%r8,%rax,4), %ymm25 {%k1}

// CHECK: vcvtbf162bf8s	-512(,%rbp,2), %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	-512(,%rbp,2), %ymm28 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%rip){1to32}, %ymm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8s	(%rip){1to32}, %ymm30

// CHECK: vcvtbf162bf8s	1024(%rcx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	1024(%rcx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162bf8s	-256(%rdx){1to32}, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x74,0x42,0x80]
          vcvtbf162bf8s	-256(%rdx){1to32}, %ymm8 {%k1} {z}

// CHECK: vcvtbf162hf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0xf2]
          vcvtbf162hf8	%xmm2, %xmm6

// CHECK: vcvtbf162hf8	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x18,0xf3]
          vcvtbf162hf8	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162hf8	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x18,0xe1]
          vcvtbf162hf8	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8x	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x18,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8x	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162hf8x	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x18,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8x	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162hf8x	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8x	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162hf8	(%rip){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8	(%rip){1to8}, %xmm30

// CHECK: vcvtbf162hf8	1024(%rcx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	1024(%rcx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162hf8	-256(%rdx){1to8}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x18,0x42,0x80]
          vcvtbf162hf8	-256(%rdx){1to8}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162hf8	%ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0xf2]
          vcvtbf162hf8	%ymm2, %xmm6

// CHECK: vcvtbf162hf8	%ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x18,0xf3]
          vcvtbf162hf8	%ymm11, %xmm14 {%k1}

// CHECK: vcvtbf162hf8	%ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x18,0xe1]
          vcvtbf162hf8	%ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8y	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x18,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8y	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162hf8y	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x18,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8y	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162hf8y	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8y	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162hf8	(%rip){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8	(%rip){1to16}, %xmm30

// CHECK: vcvtbf162hf8	1024(%rcx){1to16}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	1024(%rcx){1to16}, %xmm3 {%k1}

// CHECK: vcvtbf162hf8	-256(%rdx){1to16}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x18,0x42,0x80]
          vcvtbf162hf8	-256(%rdx){1to16}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162hf8	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x18,0xf2]
          vcvtbf162hf8	%zmm2, %ymm6

// CHECK: vcvtbf162hf8	%zmm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x18,0xf3]
          vcvtbf162hf8	%zmm11, %ymm14 {%k1}

// CHECK: vcvtbf162hf8	%zmm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x18,0xe1]
          vcvtbf162hf8	%zmm17, %ymm20 {%k1} {z}

// CHECK: vcvtbf162hf8	268435456(%rbp,%r14,8), %ymm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x18,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	268435456(%rbp,%r14,8), %ymm22

// CHECK: vcvtbf162hf8	291(%r8,%rax,4), %ymm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x18,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	291(%r8,%rax,4), %ymm25 {%k1}

// CHECK: vcvtbf162hf8	-512(,%rbp,2), %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	-512(,%rbp,2), %ymm28 {%k1} {z}

// CHECK: vcvtbf162hf8	(%rip){1to32}, %ymm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8	(%rip){1to32}, %ymm30

// CHECK: vcvtbf162hf8	1024(%rcx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	1024(%rcx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162hf8	-256(%rdx){1to32}, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x18,0x42,0x80]
          vcvtbf162hf8	-256(%rdx){1to32}, %ymm8 {%k1} {z}

// CHECK: vcvtbf162hf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0xf2]
          vcvtbf162hf8s	%xmm2, %xmm6

// CHECK: vcvtbf162hf8s	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x1b,0xf3]
          vcvtbf162hf8s	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162hf8s	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x1b,0xe1]
          vcvtbf162hf8s	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8sx	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x1b,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8sx	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162hf8sx	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x1b,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8sx	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162hf8sx	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8sx	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%rip){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8s	(%rip){1to8}, %xmm30

// CHECK: vcvtbf162hf8s	1024(%rcx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	1024(%rcx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162hf8s	-256(%rdx){1to8}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x1b,0x42,0x80]
          vcvtbf162hf8s	-256(%rdx){1to8}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162hf8s	%ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0xf2]
          vcvtbf162hf8s	%ymm2, %xmm6

// CHECK: vcvtbf162hf8s	%ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x1b,0xf3]
          vcvtbf162hf8s	%ymm11, %xmm14 {%k1}

// CHECK: vcvtbf162hf8s	%ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x1b,0xe1]
          vcvtbf162hf8s	%ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8sy	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x1b,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8sy	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162hf8sy	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x1b,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8sy	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162hf8sy	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8sy	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%rip){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8s	(%rip){1to16}, %xmm30

// CHECK: vcvtbf162hf8s	1024(%rcx){1to16}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	1024(%rcx){1to16}, %xmm3 {%k1}

// CHECK: vcvtbf162hf8s	-256(%rdx){1to16}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x1b,0x42,0x80]
          vcvtbf162hf8s	-256(%rdx){1to16}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162hf8s	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x1b,0xf2]
          vcvtbf162hf8s	%zmm2, %ymm6

// CHECK: vcvtbf162hf8s	%zmm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x1b,0xf3]
          vcvtbf162hf8s	%zmm11, %ymm14 {%k1}

// CHECK: vcvtbf162hf8s	%zmm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x1b,0xe1]
          vcvtbf162hf8s	%zmm17, %ymm20 {%k1} {z}

// CHECK: vcvtbf162hf8s	268435456(%rbp,%r14,8), %ymm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x1b,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	268435456(%rbp,%r14,8), %ymm22

// CHECK: vcvtbf162hf8s	291(%r8,%rax,4), %ymm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x1b,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	291(%r8,%rax,4), %ymm25 {%k1}

// CHECK: vcvtbf162hf8s	-512(,%rbp,2), %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	-512(,%rbp,2), %ymm28 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%rip){1to32}, %ymm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8s	(%rip){1to32}, %ymm30

// CHECK: vcvtbf162hf8s	1024(%rcx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	1024(%rcx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162hf8s	-256(%rdx){1to32}, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x1b,0x42,0x80]
          vcvtbf162hf8s	-256(%rdx){1to32}, %ymm8 {%k1} {z}

// CHECK: vcvtbf162uf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0xf2]
          vcvtbf162uf8	%xmm2, %xmm6

// CHECK: vcvtbf162uf8	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x16,0xf3]
          vcvtbf162uf8	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162uf8	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x16,0xe1]
          vcvtbf162uf8	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8x	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x16,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8x	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162uf8x	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x16,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8x	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162uf8x	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8x	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162uf8	(%rip){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8	(%rip){1to8}, %xmm30

// CHECK: vcvtbf162uf8	1024(%rcx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	1024(%rcx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162uf8	-256(%rdx){1to8}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x16,0x42,0x80]
          vcvtbf162uf8	-256(%rdx){1to8}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162uf8	%ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0xf2]
          vcvtbf162uf8	%ymm2, %xmm6

// CHECK: vcvtbf162uf8	%ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x16,0xf3]
          vcvtbf162uf8	%ymm11, %xmm14 {%k1}

// CHECK: vcvtbf162uf8	%ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x16,0xe1]
          vcvtbf162uf8	%ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8y	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x16,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8y	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162uf8y	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x16,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8y	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162uf8y	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8y	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162uf8	(%rip){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8	(%rip){1to16}, %xmm30

// CHECK: vcvtbf162uf8	1024(%rcx){1to16}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	1024(%rcx){1to16}, %xmm3 {%k1}

// CHECK: vcvtbf162uf8	-256(%rdx){1to16}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x16,0x42,0x80]
          vcvtbf162uf8	-256(%rdx){1to16}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162uf8	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x16,0xf2]
          vcvtbf162uf8	%zmm2, %ymm6

// CHECK: vcvtbf162uf8	%zmm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x16,0xf3]
          vcvtbf162uf8	%zmm11, %ymm14 {%k1}

// CHECK: vcvtbf162uf8	%zmm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x16,0xe1]
          vcvtbf162uf8	%zmm17, %ymm20 {%k1} {z}

// CHECK: vcvtbf162uf8	268435456(%rbp,%r14,8), %ymm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x16,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	268435456(%rbp,%r14,8), %ymm22

// CHECK: vcvtbf162uf8	291(%r8,%rax,4), %ymm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x16,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	291(%r8,%rax,4), %ymm25 {%k1}

// CHECK: vcvtbf162uf8	-512(,%rbp,2), %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	-512(,%rbp,2), %ymm28 {%k1} {z}

// CHECK: vcvtbf162uf8	(%rip){1to32}, %ymm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8	(%rip){1to32}, %ymm30

// CHECK: vcvtbf162uf8	1024(%rcx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	1024(%rcx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162uf8	-256(%rdx){1to32}, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x16,0x42,0x80]
          vcvtbf162uf8	-256(%rdx){1to32}, %ymm8 {%k1} {z}

// CHECK: vcvtbf162uf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0xf2]
          vcvtbf162uf8s	%xmm2, %xmm6

// CHECK: vcvtbf162uf8s	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x17,0xf3]
          vcvtbf162uf8s	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162uf8s	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x17,0xe1]
          vcvtbf162uf8s	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8sx	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x17,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8sx	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162uf8sx	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x17,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8sx	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162uf8sx	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8sx	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%rip){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8s	(%rip){1to8}, %xmm30

// CHECK: vcvtbf162uf8s	1024(%rcx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	1024(%rcx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162uf8s	-256(%rdx){1to8}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x17,0x42,0x80]
          vcvtbf162uf8s	-256(%rdx){1to8}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162uf8s	%ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0xf2]
          vcvtbf162uf8s	%ymm2, %xmm6

// CHECK: vcvtbf162uf8s	%ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x17,0xf3]
          vcvtbf162uf8s	%ymm11, %xmm14 {%k1}

// CHECK: vcvtbf162uf8s	%ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x17,0xe1]
          vcvtbf162uf8s	%ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8sy	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x17,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8sy	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf162uf8sy	291(%r8,%rax,4), %xmm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x17,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8sy	291(%r8,%rax,4), %xmm25 {%k1}

// CHECK: vcvtbf162uf8sy	-512(,%rbp,2), %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8sy	-512(,%rbp,2), %xmm28 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%rip){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8s	(%rip){1to16}, %xmm30

// CHECK: vcvtbf162uf8s	1024(%rcx){1to16}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	1024(%rcx){1to16}, %xmm3 {%k1}

// CHECK: vcvtbf162uf8s	-256(%rdx){1to16}, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x17,0x42,0x80]
          vcvtbf162uf8s	-256(%rdx){1to16}, %xmm8 {%k1} {z}

// CHECK: vcvtbf162uf8s	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x17,0xf2]
          vcvtbf162uf8s	%zmm2, %ymm6

// CHECK: vcvtbf162uf8s	%zmm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x17,0xf3]
          vcvtbf162uf8s	%zmm11, %ymm14 {%k1}

// CHECK: vcvtbf162uf8s	%zmm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x17,0xe1]
          vcvtbf162uf8s	%zmm17, %ymm20 {%k1} {z}

// CHECK: vcvtbf162uf8s	268435456(%rbp,%r14,8), %ymm22
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x17,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	268435456(%rbp,%r14,8), %ymm22

// CHECK: vcvtbf162uf8s	291(%r8,%rax,4), %ymm25 {%k1}
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x17,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	291(%r8,%rax,4), %ymm25 {%k1}

// CHECK: vcvtbf162uf8s	-512(,%rbp,2), %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	-512(,%rbp,2), %ymm28 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%rip){1to32}, %ymm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8s	(%rip){1to32}, %ymm30

// CHECK: vcvtbf162uf8s	1024(%rcx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	1024(%rcx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162uf8s	-256(%rdx){1to32}, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x17,0x42,0x80]
          vcvtbf162uf8s	-256(%rdx){1to32}, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162bf8	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x72,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8	%xmm2, %xmm6, %xmm11

// CHECK: vcvt2bf162bf8	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc2,0xf7,0x01,0x74,0xe6]
          vcvt2bf162bf8	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvt2bf162bf8	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x22,0xb7,0x81,0x74,0xe6]
          vcvt2bf162bf8	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162bf8	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb2,0x8f,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvt2bf162bf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd2,0xbf,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvt2bf162bf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xcf,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvt2bf162bf8	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe2,0x8f,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvt2bf162bf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe2,0xdf,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvt2bf162bf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xb7,0x91,0x74,0x62,0x80]
          vcvt2bf162bf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162bf8	%ymm30, %ymm3, %ymm8
// CHECK: encoding: [0x62,0x12,0xe7,0x28,0x74,0xc6]
          vcvt2bf162bf8	%ymm30, %ymm3, %ymm8

// CHECK: vcvt2bf162bf8	%ymm2, %ymm6, %ymm11 {%k1}
// CHECK: encoding: [0x62,0x72,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8	%ymm2, %ymm6, %ymm11 {%k1}

// CHECK: vcvt2bf162bf8	%ymm14, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc2,0xf7,0xa1,0x74,0xe6]
          vcvt2bf162bf8	%ymm14, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162bf8	268435456(%rbp,%r14,8), %ymm22, %ymm25
// CHECK: encoding: [0x62,0x22,0xcf,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	268435456(%rbp,%r14,8), %ymm22, %ymm25

// CHECK: vcvt2bf162bf8	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}
// CHECK: encoding: [0x62,0x42,0x9f,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}

// CHECK: vcvt2bf162bf8	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xe7,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162bf8	(%rip){1to16}, %ymm2, %ymm6
// CHECK: encoding: [0x62,0xf2,0xef,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8	(%rip){1to16}, %ymm2, %ymm6

// CHECK: vcvt2bf162bf8	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x72,0xa7,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}

// CHECK: vcvt2bf162bf8	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe2,0xf7,0xb1,0x74,0x62,0x80]
          vcvt2bf162bf8	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162bf8	%zmm22, %zmm25, %zmm28
// CHECK: encoding: [0x62,0x22,0xb7,0x40,0x74,0xe6]
          vcvt2bf162bf8	%zmm22, %zmm25, %zmm28

// CHECK: vcvt2bf162bf8	%zmm30, %zmm3, %zmm8 {%k1}
// CHECK: encoding: [0x62,0x12,0xe7,0x49,0x74,0xc6]
          vcvt2bf162bf8	%zmm30, %zmm3, %zmm8 {%k1}

// CHECK: vcvt2bf162bf8	%zmm2, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8	%zmm2, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162bf8	268435456(%rbp,%r14,8), %zmm14, %zmm17
// CHECK: encoding: [0x62,0xa2,0x8f,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	268435456(%rbp,%r14,8), %zmm14, %zmm17

// CHECK: vcvt2bf162bf8	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}
// CHECK: encoding: [0x62,0xc2,0xdf,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}

// CHECK: vcvt2bf162bf8	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xb7,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}

// CHECK: vcvt2bf162bf8	(%rip){1to32}, %zmm30, %zmm3
// CHECK: encoding: [0x62,0xf2,0x8f,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8	(%rip){1to32}, %zmm30, %zmm3

// CHECK: vcvt2bf162bf8	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}
// CHECK: encoding: [0x62,0xf2,0xbf,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}

// CHECK: vcvt2bf162bf8	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xcf,0xd9,0x74,0x5a,0x80]
          vcvt2bf162bf8	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162bf8s	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8s	%xmm2, %xmm6, %xmm11

// CHECK: vcvt2bf162bf8s	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x74,0xe6]
          vcvt2bf162bf8s	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvt2bf162bf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x74,0xe6]
          vcvt2bf162bf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162bf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvt2bf162bf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvt2bf162bf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvt2bf162bf8s	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8s	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvt2bf162bf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvt2bf162bf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x74,0x62,0x80]
          vcvt2bf162bf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162bf8s	%ymm30, %ymm3, %ymm8
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x74,0xc6]
          vcvt2bf162bf8s	%ymm30, %ymm3, %ymm8

// CHECK: vcvt2bf162bf8s	%ymm2, %ymm6, %ymm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8s	%ymm2, %ymm6, %ymm11 {%k1}

// CHECK: vcvt2bf162bf8s	%ymm14, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x74,0xe6]
          vcvt2bf162bf8s	%ymm14, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162bf8s	268435456(%rbp,%r14,8), %ymm22, %ymm25
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	268435456(%rbp,%r14,8), %ymm22, %ymm25

// CHECK: vcvt2bf162bf8s	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}

// CHECK: vcvt2bf162bf8s	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162bf8s	(%rip){1to16}, %ymm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8s	(%rip){1to16}, %ymm2, %ymm6

// CHECK: vcvt2bf162bf8s	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}

// CHECK: vcvt2bf162bf8s	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x74,0x62,0x80]
          vcvt2bf162bf8s	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162bf8s	%zmm22, %zmm25, %zmm28
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x74,0xe6]
          vcvt2bf162bf8s	%zmm22, %zmm25, %zmm28

// CHECK: vcvt2bf162bf8s	%zmm30, %zmm3, %zmm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x74,0xc6]
          vcvt2bf162bf8s	%zmm30, %zmm3, %zmm8 {%k1}

// CHECK: vcvt2bf162bf8s	%zmm2, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8s	%zmm2, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162bf8s	268435456(%rbp,%r14,8), %zmm14, %zmm17
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	268435456(%rbp,%r14,8), %zmm14, %zmm17

// CHECK: vcvt2bf162bf8s	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}

// CHECK: vcvt2bf162bf8s	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}

// CHECK: vcvt2bf162bf8s	(%rip){1to32}, %zmm30, %zmm3
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8s	(%rip){1to32}, %zmm30, %zmm3

// CHECK: vcvt2bf162bf8s	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}

// CHECK: vcvt2bf162bf8s	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x74,0x5a,0x80]
          vcvt2bf162bf8s	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162hf8	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x18,0xda]
          vcvt2bf162hf8	%xmm2, %xmm6, %xmm11

// CHECK: vcvt2bf162hf8	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x18,0xe6]
          vcvt2bf162hf8	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvt2bf162hf8	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x18,0xe6]
          vcvt2bf162hf8	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162hf8	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x18,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvt2bf162hf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x18,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvt2bf162hf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x18,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvt2bf162hf8	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x18,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvt2bf162hf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvt2bf162hf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x18,0x62,0x80]
          vcvt2bf162hf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162hf8	%ymm30, %ymm3, %ymm8
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x18,0xc6]
          vcvt2bf162hf8	%ymm30, %ymm3, %ymm8

// CHECK: vcvt2bf162hf8	%ymm2, %ymm6, %ymm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x18,0xda]
          vcvt2bf162hf8	%ymm2, %ymm6, %ymm11 {%k1}

// CHECK: vcvt2bf162hf8	%ymm14, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x18,0xe6]
          vcvt2bf162hf8	%ymm14, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162hf8	268435456(%rbp,%r14,8), %ymm22, %ymm25
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	268435456(%rbp,%r14,8), %ymm22, %ymm25

// CHECK: vcvt2bf162hf8	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}

// CHECK: vcvt2bf162hf8	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162hf8	(%rip){1to16}, %ymm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8	(%rip){1to16}, %ymm2, %ymm6

// CHECK: vcvt2bf162hf8	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}

// CHECK: vcvt2bf162hf8	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x18,0x62,0x80]
          vcvt2bf162hf8	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162hf8	%zmm22, %zmm25, %zmm28
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x18,0xe6]
          vcvt2bf162hf8	%zmm22, %zmm25, %zmm28

// CHECK: vcvt2bf162hf8	%zmm30, %zmm3, %zmm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x18,0xc6]
          vcvt2bf162hf8	%zmm30, %zmm3, %zmm8 {%k1}

// CHECK: vcvt2bf162hf8	%zmm2, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x18,0xda]
          vcvt2bf162hf8	%zmm2, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162hf8	268435456(%rbp,%r14,8), %zmm14, %zmm17
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	268435456(%rbp,%r14,8), %zmm14, %zmm17

// CHECK: vcvt2bf162hf8	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}

// CHECK: vcvt2bf162hf8	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}

// CHECK: vcvt2bf162hf8	(%rip){1to32}, %zmm30, %zmm3
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x18,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8	(%rip){1to32}, %zmm30, %zmm3

// CHECK: vcvt2bf162hf8	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x18,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}

// CHECK: vcvt2bf162hf8	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x18,0x5a,0x80]
          vcvt2bf162hf8	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162hf8s	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x1b,0xda]
          vcvt2bf162hf8s	%xmm2, %xmm6, %xmm11

// CHECK: vcvt2bf162hf8s	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x1b,0xe6]
          vcvt2bf162hf8s	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvt2bf162hf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x1b,0xe6]
          vcvt2bf162hf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162hf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x1b,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvt2bf162hf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x1b,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvt2bf162hf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x1b,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvt2bf162hf8s	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x1b,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8s	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvt2bf162hf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvt2bf162hf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x1b,0x62,0x80]
          vcvt2bf162hf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162hf8s	%ymm30, %ymm3, %ymm8
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x1b,0xc6]
          vcvt2bf162hf8s	%ymm30, %ymm3, %ymm8

// CHECK: vcvt2bf162hf8s	%ymm2, %ymm6, %ymm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x1b,0xda]
          vcvt2bf162hf8s	%ymm2, %ymm6, %ymm11 {%k1}

// CHECK: vcvt2bf162hf8s	%ymm14, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x1b,0xe6]
          vcvt2bf162hf8s	%ymm14, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162hf8s	268435456(%rbp,%r14,8), %ymm22, %ymm25
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	268435456(%rbp,%r14,8), %ymm22, %ymm25

// CHECK: vcvt2bf162hf8s	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}

// CHECK: vcvt2bf162hf8s	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162hf8s	(%rip){1to16}, %ymm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8s	(%rip){1to16}, %ymm2, %ymm6

// CHECK: vcvt2bf162hf8s	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}

// CHECK: vcvt2bf162hf8s	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x1b,0x62,0x80]
          vcvt2bf162hf8s	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162hf8s	%zmm22, %zmm25, %zmm28
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x1b,0xe6]
          vcvt2bf162hf8s	%zmm22, %zmm25, %zmm28

// CHECK: vcvt2bf162hf8s	%zmm30, %zmm3, %zmm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x1b,0xc6]
          vcvt2bf162hf8s	%zmm30, %zmm3, %zmm8 {%k1}

// CHECK: vcvt2bf162hf8s	%zmm2, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x1b,0xda]
          vcvt2bf162hf8s	%zmm2, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162hf8s	268435456(%rbp,%r14,8), %zmm14, %zmm17
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	268435456(%rbp,%r14,8), %zmm14, %zmm17

// CHECK: vcvt2bf162hf8s	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}

// CHECK: vcvt2bf162hf8s	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}

// CHECK: vcvt2bf162hf8s	(%rip){1to32}, %zmm30, %zmm3
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x1b,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8s	(%rip){1to32}, %zmm30, %zmm3

// CHECK: vcvt2bf162hf8s	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x1b,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}

// CHECK: vcvt2bf162hf8s	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x1b,0x5a,0x80]
          vcvt2bf162hf8s	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162uf8	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x16,0xda]
          vcvt2bf162uf8	%xmm2, %xmm6, %xmm11

// CHECK: vcvt2bf162uf8	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x16,0xe6]
          vcvt2bf162uf8	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvt2bf162uf8	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x16,0xe6]
          vcvt2bf162uf8	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162uf8	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x16,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvt2bf162uf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x16,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvt2bf162uf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x16,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvt2bf162uf8	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x16,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvt2bf162uf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x16,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvt2bf162uf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x16,0x62,0x80]
          vcvt2bf162uf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162uf8	%ymm30, %ymm3, %ymm8
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x16,0xc6]
          vcvt2bf162uf8	%ymm30, %ymm3, %ymm8

// CHECK: vcvt2bf162uf8	%ymm2, %ymm6, %ymm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x16,0xda]
          vcvt2bf162uf8	%ymm2, %ymm6, %ymm11 {%k1}

// CHECK: vcvt2bf162uf8	%ymm14, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x16,0xe6]
          vcvt2bf162uf8	%ymm14, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162uf8	268435456(%rbp,%r14,8), %ymm22, %ymm25
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x16,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	268435456(%rbp,%r14,8), %ymm22, %ymm25

// CHECK: vcvt2bf162uf8	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x16,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}

// CHECK: vcvt2bf162uf8	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x16,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162uf8	(%rip){1to16}, %ymm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8	(%rip){1to16}, %ymm2, %ymm6

// CHECK: vcvt2bf162uf8	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x16,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}

// CHECK: vcvt2bf162uf8	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x16,0x62,0x80]
          vcvt2bf162uf8	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162uf8	%zmm22, %zmm25, %zmm28
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x16,0xe6]
          vcvt2bf162uf8	%zmm22, %zmm25, %zmm28

// CHECK: vcvt2bf162uf8	%zmm30, %zmm3, %zmm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x16,0xc6]
          vcvt2bf162uf8	%zmm30, %zmm3, %zmm8 {%k1}

// CHECK: vcvt2bf162uf8	%zmm2, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x16,0xda]
          vcvt2bf162uf8	%zmm2, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162uf8	268435456(%rbp,%r14,8), %zmm14, %zmm17
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x16,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	268435456(%rbp,%r14,8), %zmm14, %zmm17

// CHECK: vcvt2bf162uf8	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x16,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}

// CHECK: vcvt2bf162uf8	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}

// CHECK: vcvt2bf162uf8	(%rip){1to32}, %zmm30, %zmm3
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x16,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8	(%rip){1to32}, %zmm30, %zmm3

// CHECK: vcvt2bf162uf8	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x16,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}

// CHECK: vcvt2bf162uf8	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x16,0x5a,0x80]
          vcvt2bf162uf8	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162uf8s	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x17,0xda]
          vcvt2bf162uf8s	%xmm2, %xmm6, %xmm11

// CHECK: vcvt2bf162uf8s	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x17,0xe6]
          vcvt2bf162uf8s	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvt2bf162uf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x17,0xe6]
          vcvt2bf162uf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162uf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x17,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvt2bf162uf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x17,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvt2bf162uf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x17,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvt2bf162uf8s	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x17,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8s	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvt2bf162uf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x17,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvt2bf162uf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x17,0x62,0x80]
          vcvt2bf162uf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvt2bf162uf8s	%ymm30, %ymm3, %ymm8
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x17,0xc6]
          vcvt2bf162uf8s	%ymm30, %ymm3, %ymm8

// CHECK: vcvt2bf162uf8s	%ymm2, %ymm6, %ymm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x17,0xda]
          vcvt2bf162uf8s	%ymm2, %ymm6, %ymm11 {%k1}

// CHECK: vcvt2bf162uf8s	%ymm14, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x17,0xe6]
          vcvt2bf162uf8s	%ymm14, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162uf8s	268435456(%rbp,%r14,8), %ymm22, %ymm25
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x17,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	268435456(%rbp,%r14,8), %ymm22, %ymm25

// CHECK: vcvt2bf162uf8s	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x17,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	291(%r8,%rax,4), %ymm28, %ymm30 {%k1}

// CHECK: vcvt2bf162uf8s	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x17,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	-512(,%rbp,2), %ymm3, %ymm8 {%k1} {z}

// CHECK: vcvt2bf162uf8s	(%rip){1to16}, %ymm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8s	(%rip){1to16}, %ymm2, %ymm6

// CHECK: vcvt2bf162uf8s	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x17,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	1024(%rcx){1to16}, %ymm11, %ymm14 {%k1}

// CHECK: vcvt2bf162uf8s	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x17,0x62,0x80]
          vcvt2bf162uf8s	-256(%rdx){1to16}, %ymm17, %ymm20 {%k1} {z}

// CHECK: vcvt2bf162uf8s	%zmm22, %zmm25, %zmm28
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x17,0xe6]
          vcvt2bf162uf8s	%zmm22, %zmm25, %zmm28

// CHECK: vcvt2bf162uf8s	%zmm30, %zmm3, %zmm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x17,0xc6]
          vcvt2bf162uf8s	%zmm30, %zmm3, %zmm8 {%k1}

// CHECK: vcvt2bf162uf8s	%zmm2, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x17,0xda]
          vcvt2bf162uf8s	%zmm2, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvt2bf162uf8s	268435456(%rbp,%r14,8), %zmm14, %zmm17
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x17,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	268435456(%rbp,%r14,8), %zmm14, %zmm17

// CHECK: vcvt2bf162uf8s	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x17,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	291(%r8,%rax,4), %zmm20, %zmm22 {%k1}

// CHECK: vcvt2bf162uf8s	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	-512(,%rbp,2), %zmm25, %zmm28 {%k1} {z}

// CHECK: vcvt2bf162uf8s	(%rip){1to32}, %zmm30, %zmm3
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x17,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8s	(%rip){1to32}, %zmm30, %zmm3

// CHECK: vcvt2bf162uf8s	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x17,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	1024(%rcx){1to32}, %zmm8, %zmm2 {%k1}

// CHECK: vcvt2bf162uf8s	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x17,0x5a,0x80]
          vcvt2bf162uf8s	-256(%rdx){1to32}, %zmm6, %zmm11 {%k1} {z}

// CHECK: vcvtbf162bf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8x	%xmm2, %xmm6

// CHECK: vcvtbf162bf8	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x52,0xfe,0x09,0x74,0xf3]
          vcvtbf162bf8x	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162bf8	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa2,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8x	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8	(%rip){1to8}, %xmm22
// CHECK: encoding: [0x62,0xe2,0xfe,0x18,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8x	(%rip){1to8}, %xmm22

// CHECK: vcvtbf162bf8	1024(%rcx){1to8}, %xmm25 {%k1}
// CHECK: encoding: [0x62,0x62,0xfe,0x19,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162bf8x	1024(%rcx){1to8}, %xmm25 {%k1}

// CHECK: vcvtbf162bf8	-256(%rdx){1to8}, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xfe,0x99,0x74,0x62,0x80]
          vcvtbf162bf8x	-256(%rdx){1to8}, %xmm28 {%k1} {z}

// CHECK: vcvtbf162bf8	%ymm30, %xmm3
// CHECK: encoding: [0x62,0x92,0xfe,0x28,0x74,0xde]
          vcvtbf162bf8y	%ymm30, %xmm3

// CHECK: vcvtbf162bf8	%ymm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd2,0xfe,0x29,0x74,0xd0]
          vcvtbf162bf8y	%ymm8, %xmm2 {%k1}

// CHECK: vcvtbf162bf8	%ymm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xfe,0xa9,0x74,0xde]
          vcvtbf162bf8y	%ymm6, %xmm11 {%k1} {z}

// CHECK: vcvtbf162bf8	(%rip){1to16}, %xmm14
// CHECK: encoding: [0x62,0x72,0xfe,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8y	(%rip){1to16}, %xmm14

// CHECK: vcvtbf162bf8	1024(%rcx){1to16}, %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe2,0xfe,0x39,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162bf8y	1024(%rcx){1to16}, %xmm17 {%k1}

// CHECK: vcvtbf162bf8	-256(%rdx){1to16}, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe2,0xfe,0xb9,0x74,0x62,0x80]
          vcvtbf162bf8y	-256(%rdx){1to16}, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8sx	%xmm2, %xmm6

// CHECK: vcvtbf162bf8s	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x74,0xf3]
          vcvtbf162bf8sx	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162bf8s	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8sx	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%rip){1to8}, %xmm22
// CHECK: encoding: [0x62,0xe5,0xfe,0x18,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8sx	(%rip){1to8}, %xmm22

// CHECK: vcvtbf162bf8s	1024(%rcx){1to8}, %xmm25 {%k1}
// CHECK: encoding: [0x62,0x65,0xfe,0x19,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162bf8sx	1024(%rcx){1to8}, %xmm25 {%k1}

// CHECK: vcvtbf162bf8s	-256(%rdx){1to8}, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x99,0x74,0x62,0x80]
          vcvtbf162bf8sx	-256(%rdx){1to8}, %xmm28 {%k1} {z}

// CHECK: vcvtbf162bf8s	%ymm30, %xmm3
// CHECK: encoding: [0x62,0x95,0xfe,0x28,0x74,0xde]
          vcvtbf162bf8sy	%ymm30, %xmm3

// CHECK: vcvtbf162bf8s	%ymm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xfe,0x29,0x74,0xd0]
          vcvtbf162bf8sy	%ymm8, %xmm2 {%k1}

// CHECK: vcvtbf162bf8s	%ymm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xa9,0x74,0xde]
          vcvtbf162bf8sy	%ymm6, %xmm11 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%rip){1to16}, %xmm14
// CHECK: encoding: [0x62,0x75,0xfe,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8sy	(%rip){1to16}, %xmm14

// CHECK: vcvtbf162bf8s	1024(%rcx){1to16}, %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe5,0xfe,0x39,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162bf8sy	1024(%rcx){1to16}, %xmm17 {%k1}

// CHECK: vcvtbf162bf8s	-256(%rdx){1to16}, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xfe,0xb9,0x74,0x62,0x80]
          vcvtbf162bf8sy	-256(%rdx){1to16}, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0xf2]
          vcvtbf162hf8x	%xmm2, %xmm6

// CHECK: vcvtbf162hf8	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x18,0xf3]
          vcvtbf162hf8x	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162hf8	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x18,0xe1]
          vcvtbf162hf8x	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8	(%rip){1to8}, %xmm22
// CHECK: encoding: [0x62,0xe5,0xfe,0x18,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8x	(%rip){1to8}, %xmm22

// CHECK: vcvtbf162hf8	1024(%rcx){1to8}, %xmm25 {%k1}
// CHECK: encoding: [0x62,0x65,0xfe,0x19,0x18,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162hf8x	1024(%rcx){1to8}, %xmm25 {%k1}

// CHECK: vcvtbf162hf8	-256(%rdx){1to8}, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x99,0x18,0x62,0x80]
          vcvtbf162hf8x	-256(%rdx){1to8}, %xmm28 {%k1} {z}

// CHECK: vcvtbf162hf8	%ymm30, %xmm3
// CHECK: encoding: [0x62,0x95,0xfe,0x28,0x18,0xde]
          vcvtbf162hf8y	%ymm30, %xmm3

// CHECK: vcvtbf162hf8	%ymm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xfe,0x29,0x18,0xd0]
          vcvtbf162hf8y	%ymm8, %xmm2 {%k1}

// CHECK: vcvtbf162hf8	%ymm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xa9,0x18,0xde]
          vcvtbf162hf8y	%ymm6, %xmm11 {%k1} {z}

// CHECK: vcvtbf162hf8	(%rip){1to16}, %xmm14
// CHECK: encoding: [0x62,0x75,0xfe,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8y	(%rip){1to16}, %xmm14

// CHECK: vcvtbf162hf8	1024(%rcx){1to16}, %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe5,0xfe,0x39,0x18,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162hf8y	1024(%rcx){1to16}, %xmm17 {%k1}

// CHECK: vcvtbf162hf8	-256(%rdx){1to16}, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xfe,0xb9,0x18,0x62,0x80]
          vcvtbf162hf8y	-256(%rdx){1to16}, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0xf2]
          vcvtbf162hf8sx	%xmm2, %xmm6

// CHECK: vcvtbf162hf8s	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x1b,0xf3]
          vcvtbf162hf8sx	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162hf8s	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x1b,0xe1]
          vcvtbf162hf8sx	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%rip){1to8}, %xmm22
// CHECK: encoding: [0x62,0xe5,0xfe,0x18,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8sx	(%rip){1to8}, %xmm22

// CHECK: vcvtbf162hf8s	1024(%rcx){1to8}, %xmm25 {%k1}
// CHECK: encoding: [0x62,0x65,0xfe,0x19,0x1b,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162hf8sx	1024(%rcx){1to8}, %xmm25 {%k1}

// CHECK: vcvtbf162hf8s	-256(%rdx){1to8}, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x99,0x1b,0x62,0x80]
          vcvtbf162hf8sx	-256(%rdx){1to8}, %xmm28 {%k1} {z}

// CHECK: vcvtbf162hf8s	%ymm30, %xmm3
// CHECK: encoding: [0x62,0x95,0xfe,0x28,0x1b,0xde]
          vcvtbf162hf8sy	%ymm30, %xmm3

// CHECK: vcvtbf162hf8s	%ymm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xfe,0x29,0x1b,0xd0]
          vcvtbf162hf8sy	%ymm8, %xmm2 {%k1}

// CHECK: vcvtbf162hf8s	%ymm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xa9,0x1b,0xde]
          vcvtbf162hf8sy	%ymm6, %xmm11 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%rip){1to16}, %xmm14
// CHECK: encoding: [0x62,0x75,0xfe,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8sy	(%rip){1to16}, %xmm14

// CHECK: vcvtbf162hf8s	1024(%rcx){1to16}, %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe5,0xfe,0x39,0x1b,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162hf8sy	1024(%rcx){1to16}, %xmm17 {%k1}

// CHECK: vcvtbf162hf8s	-256(%rdx){1to16}, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xfe,0xb9,0x1b,0x62,0x80]
          vcvtbf162hf8sy	-256(%rdx){1to16}, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0xf2]
          vcvtbf162uf8x	%xmm2, %xmm6

// CHECK: vcvtbf162uf8	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x16,0xf3]
          vcvtbf162uf8x	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162uf8	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x16,0xe1]
          vcvtbf162uf8x	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8	(%rip){1to8}, %xmm22
// CHECK: encoding: [0x62,0xe5,0xfe,0x18,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8x	(%rip){1to8}, %xmm22

// CHECK: vcvtbf162uf8	1024(%rcx){1to8}, %xmm25 {%k1}
// CHECK: encoding: [0x62,0x65,0xfe,0x19,0x16,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162uf8x	1024(%rcx){1to8}, %xmm25 {%k1}

// CHECK: vcvtbf162uf8	-256(%rdx){1to8}, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x99,0x16,0x62,0x80]
          vcvtbf162uf8x	-256(%rdx){1to8}, %xmm28 {%k1} {z}

// CHECK: vcvtbf162uf8	%ymm30, %xmm3
// CHECK: encoding: [0x62,0x95,0xfe,0x28,0x16,0xde]
          vcvtbf162uf8y	%ymm30, %xmm3

// CHECK: vcvtbf162uf8	%ymm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xfe,0x29,0x16,0xd0]
          vcvtbf162uf8y	%ymm8, %xmm2 {%k1}

// CHECK: vcvtbf162uf8	%ymm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xa9,0x16,0xde]
          vcvtbf162uf8y	%ymm6, %xmm11 {%k1} {z}

// CHECK: vcvtbf162uf8	(%rip){1to16}, %xmm14
// CHECK: encoding: [0x62,0x75,0xfe,0x38,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8y	(%rip){1to16}, %xmm14

// CHECK: vcvtbf162uf8	1024(%rcx){1to16}, %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe5,0xfe,0x39,0x16,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162uf8y	1024(%rcx){1to16}, %xmm17 {%k1}

// CHECK: vcvtbf162uf8	-256(%rdx){1to16}, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xfe,0xb9,0x16,0x62,0x80]
          vcvtbf162uf8y	-256(%rdx){1to16}, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0xf2]
          vcvtbf162uf8sx	%xmm2, %xmm6

// CHECK: vcvtbf162uf8s	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x17,0xf3]
          vcvtbf162uf8sx	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf162uf8s	%xmm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x17,0xe1]
          vcvtbf162uf8sx	%xmm17, %xmm20 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%rip){1to8}, %xmm22
// CHECK: encoding: [0x62,0xe5,0xfe,0x18,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8sx	(%rip){1to8}, %xmm22

// CHECK: vcvtbf162uf8s	1024(%rcx){1to8}, %xmm25 {%k1}
// CHECK: encoding: [0x62,0x65,0xfe,0x19,0x17,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162uf8sx	1024(%rcx){1to8}, %xmm25 {%k1}

// CHECK: vcvtbf162uf8s	-256(%rdx){1to8}, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xfe,0x99,0x17,0x62,0x80]
          vcvtbf162uf8sx	-256(%rdx){1to8}, %xmm28 {%k1} {z}

// CHECK: vcvtbf162uf8s	%ymm30, %xmm3
// CHECK: encoding: [0x62,0x95,0xfe,0x28,0x17,0xde]
          vcvtbf162uf8sy	%ymm30, %xmm3

// CHECK: vcvtbf162uf8s	%ymm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xfe,0x29,0x17,0xd0]
          vcvtbf162uf8sy	%ymm8, %xmm2 {%k1}

// CHECK: vcvtbf162uf8s	%ymm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xfe,0xa9,0x17,0xde]
          vcvtbf162uf8sy	%ymm6, %xmm11 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%rip){1to16}, %xmm14
// CHECK: encoding: [0x62,0x75,0xfe,0x38,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8sy	(%rip){1to16}, %xmm14

// CHECK: vcvtbf162uf8s	1024(%rcx){1to16}, %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe5,0xfe,0x39,0x17,0x89,0x00,0x04,0x00,0x00]
          vcvtbf162uf8sy	1024(%rcx){1to16}, %xmm17 {%k1}

// CHECK: vcvtbf162uf8s	-256(%rdx){1to16}, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xfe,0xb9,0x17,0x62,0x80]
          vcvtbf162uf8sy	-256(%rdx){1to16}, %xmm20 {%k1} {z}

// CHECK: vcvtbf82bf16	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xff,0x08,0x1f,0xf2]
          vcvtbf82bf16	%xmm2, %xmm6

// CHECK: vcvtbf82bf16	%xmm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x55,0xff,0x09,0x1f,0xf3]
          vcvtbf82bf16	%xmm11, %xmm14 {%k1}

// CHECK: vcvtbf82bf16	%xmm17, %xmm20 {%k2} {z}
// CHECK: encoding: [0x62,0xa5,0xff,0x8a,0x1f,0xe1]
          vcvtbf82bf16	%xmm17, %xmm20 {%k2} {z}

// CHECK: vcvtbf82bf16	268435456(%rbp,%r14,8), %xmm22
// CHECK: encoding: [0x62,0xa5,0xff,0x08,0x1f,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	268435456(%rbp,%r14,8), %xmm22

// CHECK: vcvtbf82bf16	291(%r8,%rax,4), %xmm25 {%k3}
// CHECK: encoding: [0x62,0x45,0xff,0x0b,0x1f,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	291(%r8,%rax,4), %xmm25 {%k3}

// CHECK: vcvtbf82bf16	-512(,%rbp,2), %xmm28 {%k4} {z}
// CHECK: encoding: [0x62,0x65,0xff,0x8c,0x1f,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	-512(,%rbp,2), %xmm28 {%k4} {z}

// CHECK: vcvtbf82bf16	%xmm3, %ymm8
// CHECK: encoding: [0x62,0x75,0xff,0x28,0x1f,0xc3]
          vcvtbf82bf16	%xmm3, %ymm8

// CHECK: vcvtbf82bf16	%xmm6, %ymm11 {%k5}
// CHECK: encoding: [0x62,0x75,0xff,0x2d,0x1f,0xde]
          vcvtbf82bf16	%xmm6, %ymm11 {%k5}

// CHECK: vcvtbf82bf16	%xmm14, %ymm17 {%k6} {z}
// CHECK: encoding: [0x62,0xc5,0xff,0xae,0x1f,0xce]
          vcvtbf82bf16	%xmm14, %ymm17 {%k6} {z}

// CHECK: vcvtbf82bf16	(%rip), %ymm20
// CHECK: encoding: [0x62,0xe5,0xff,0x28,0x1f,0x25,0x00,0x00,0x00,0x00]
          vcvtbf82bf16	(%rip), %ymm20

// CHECK: vcvtbf82bf16	1024(%rcx), %ymm22 {%k7}
// CHECK: encoding: [0x62,0xe5,0xff,0x2f,0x1f,0x71,0x40]
          vcvtbf82bf16	1024(%rcx), %ymm22 {%k7}

// CHECK: vcvtbf82bf16	-256(%rdx), %ymm25 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xff,0xa9,0x1f,0x4a,0xf0]
          vcvtbf82bf16	-256(%rdx), %ymm25 {%k1} {z}

// CHECK: vcvtbf82bf16	%ymm30, %zmm2
// CHECK: encoding: [0x62,0x95,0xff,0x48,0x1f,0xd6]
          vcvtbf82bf16	%ymm30, %zmm2

// CHECK: vcvtbf82bf16	%ymm8, %zmm6 {%k2}
// CHECK: encoding: [0x62,0xd5,0xff,0x4a,0x1f,0xf0]
          vcvtbf82bf16	%ymm8, %zmm6 {%k2}

// CHECK: vcvtbf82bf16	%ymm11, %zmm14 {%k3} {z}
// CHECK: encoding: [0x62,0x55,0xff,0xcb,0x1f,0xf3]
          vcvtbf82bf16	%ymm11, %zmm14 {%k3} {z}

// CHECK: vcvtbf82bf16	268435456(%rbp,%r14,8), %zmm17
// CHECK: encoding: [0x62,0xa5,0xff,0x48,0x1f,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	268435456(%rbp,%r14,8), %zmm17

// CHECK: vcvtbf82bf16	291(%r8,%rax,4), %zmm20 {%k4}
// CHECK: encoding: [0x62,0xc5,0xff,0x4c,0x1f,0xa4,0x80,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	291(%r8,%rax,4), %zmm20 {%k4}

// CHECK: vcvtbf82bf16	-512(,%rbp,2), %zmm22 {%k5} {z}
// CHECK: encoding: [0x62,0xe5,0xff,0xcd,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	-512(,%rbp,2), %zmm22 {%k5} {z}

// CHECK: vcvthf82bf16	%xmm28, %xmm30
// CHECK: encoding: [0x62,0x05,0x7f,0x08,0x1f,0xf4]
          vcvthf82bf16	%xmm28, %xmm30

// CHECK: vcvthf82bf16	%xmm3, %xmm8 {%k6}
// CHECK: encoding: [0x62,0x75,0x7f,0x0e,0x1f,0xc3]
          vcvthf82bf16	%xmm3, %xmm8 {%k6}

// CHECK: vcvthf82bf16	%xmm6, %xmm11 {%k7} {z}
// CHECK: encoding: [0x62,0x75,0x7f,0x8f,0x1f,0xde]
          vcvthf82bf16	%xmm6, %xmm11 {%k7} {z}

// CHECK: vcvthf82bf16	(%rip), %xmm14
// CHECK: encoding: [0x62,0x75,0x7f,0x08,0x1f,0x35,0x00,0x00,0x00,0x00]
          vcvthf82bf16	(%rip), %xmm14

// CHECK: vcvthf82bf16	1024(%rcx), %xmm17 {%k1}
// CHECK: encoding: [0x62,0xe5,0x7f,0x09,0x1f,0x89,0x00,0x04,0x00,0x00]
          vcvthf82bf16	1024(%rcx), %xmm17 {%k1}

// CHECK: vcvthf82bf16	-256(%rdx), %xmm20 {%k2} {z}
// CHECK: encoding: [0x62,0xe5,0x7f,0x8a,0x1f,0x62,0xe0]
          vcvthf82bf16	-256(%rdx), %xmm20 {%k2} {z}

// CHECK: vcvthf82bf16	%xmm22, %ymm25
// CHECK: encoding: [0x62,0x25,0x7f,0x28,0x1f,0xce]
          vcvthf82bf16	%xmm22, %ymm25

// CHECK: vcvthf82bf16	%xmm28, %ymm30 {%k3}
// CHECK: encoding: [0x62,0x05,0x7f,0x2b,0x1f,0xf4]
          vcvthf82bf16	%xmm28, %ymm30 {%k3}

// CHECK: vcvthf82bf16	%xmm2, %ymm6 {%k4} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0xac,0x1f,0xf2]
          vcvthf82bf16	%xmm2, %ymm6 {%k4} {z}

// CHECK: vcvthf82bf16	268435456(%rbp,%r14,8), %ymm8
// CHECK: encoding: [0x62,0x35,0x7f,0x28,0x1f,0x84,0xf5,0x00,0x00,0x00,0x10]
          vcvthf82bf16	268435456(%rbp,%r14,8), %ymm8

// CHECK: vcvthf82bf16	291(%r8,%rax,4), %ymm11 {%k5}
// CHECK: encoding: [0x62,0x55,0x7f,0x2d,0x1f,0x9c,0x80,0x23,0x01,0x00,0x00]
          vcvthf82bf16	291(%r8,%rax,4), %ymm11 {%k5}

// CHECK: vcvthf82bf16	-512(,%rbp,2), %ymm14 {%k6} {z}
// CHECK: encoding: [0x62,0x75,0x7f,0xae,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvthf82bf16	-512(,%rbp,2), %ymm14 {%k6} {z}

// CHECK: vcvthf82bf16	%ymm17, %zmm20
// CHECK: encoding: [0x62,0xa5,0x7f,0x48,0x1f,0xe1]
          vcvthf82bf16	%ymm17, %zmm20

// CHECK: vcvthf82bf16	%ymm22, %zmm25 {%k7}
// CHECK: encoding: [0x62,0x25,0x7f,0x4f,0x1f,0xce]
          vcvthf82bf16	%ymm22, %zmm25 {%k7}

// CHECK: vcvthf82bf16	%ymm28, %zmm30 {%k1} {z}
// CHECK: encoding: [0x62,0x05,0x7f,0xc9,0x1f,0xf4]
          vcvthf82bf16	%ymm28, %zmm30 {%k1} {z}

// CHECK: vcvthf82bf16	(%rip), %zmm3
// CHECK: encoding: [0x62,0xf5,0x7f,0x48,0x1f,0x1d,0x00,0x00,0x00,0x00]
          vcvthf82bf16	(%rip), %zmm3

// CHECK: vcvthf82bf16	1024(%rcx), %zmm6 {%k2}
// CHECK: encoding: [0x62,0xf5,0x7f,0x4a,0x1f,0x71,0x20]
          vcvthf82bf16	1024(%rcx), %zmm6 {%k2}

// CHECK: vcvthf82bf16	-256(%rdx), %zmm8 {%k3} {z}
// CHECK: encoding: [0x62,0x75,0x7f,0xcb,0x1f,0x42,0xf8]
          vcvthf82bf16	-256(%rdx), %zmm8 {%k3} {z}

// CHECK: vcvtbiasbf162bf8	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x72,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8	%xmm2, %xmm6, %xmm11

// CHECK: vcvtbiasbf162bf8	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc2,0xf4,0x01,0x74,0xe6]
          vcvtbiasbf162bf8	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvtbiasbf162bf8	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x22,0xb4,0x81,0x74,0xe6]
          vcvtbiasbf162bf8	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb2,0x8c,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvtbiasbf162bf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd2,0xbc,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvtbiasbf162bf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xcc,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe2,0x8c,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvtbiasbf162bf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe2,0xdc,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvtbiasbf162bf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xb4,0x91,0x74,0x62,0x80]
          vcvtbiasbf162bf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	%ymm30, %ymm3, %xmm8
// CHECK: encoding: [0x62,0x12,0xe4,0x28,0x74,0xc6]
          vcvtbiasbf162bf8	%ymm30, %ymm3, %xmm8

// CHECK: vcvtbiasbf162bf8	%ymm2, %ymm6, %xmm11 {%k1}
// CHECK: encoding: [0x62,0x72,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8	%ymm2, %ymm6, %xmm11 {%k1}

// CHECK: vcvtbiasbf162bf8	%ymm14, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc2,0xf4,0xa1,0x74,0xe6]
          vcvtbiasbf162bf8	%ymm14, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	268435456(%rbp,%r14,8), %ymm22, %xmm25
// CHECK: encoding: [0x62,0x22,0xcc,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	268435456(%rbp,%r14,8), %ymm22, %xmm25

// CHECK: vcvtbiasbf162bf8	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}
// CHECK: encoding: [0x62,0x42,0x9c,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}

// CHECK: vcvtbiasbf162bf8	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xe4,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	(%rip){1to16}, %ymm2, %xmm6
// CHECK: encoding: [0x62,0xf2,0xec,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8	(%rip){1to16}, %ymm2, %xmm6

// CHECK: vcvtbiasbf162bf8	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x72,0xa4,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}

// CHECK: vcvtbiasbf162bf8	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe2,0xf4,0xb1,0x74,0x62,0x80]
          vcvtbiasbf162bf8	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	%zmm22, %zmm25, %ymm28
// CHECK: encoding: [0x62,0x22,0xb4,0x40,0x74,0xe6]
          vcvtbiasbf162bf8	%zmm22, %zmm25, %ymm28

// CHECK: vcvtbiasbf162bf8	%zmm30, %zmm3, %ymm8 {%k1}
// CHECK: encoding: [0x62,0x12,0xe4,0x49,0x74,0xc6]
          vcvtbiasbf162bf8	%zmm30, %zmm3, %ymm8 {%k1}

// CHECK: vcvtbiasbf162bf8	%zmm2, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8	%zmm2, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	268435456(%rbp,%r14,8), %zmm14, %ymm17
// CHECK: encoding: [0x62,0xa2,0x8c,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	268435456(%rbp,%r14,8), %zmm14, %ymm17

// CHECK: vcvtbiasbf162bf8	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}
// CHECK: encoding: [0x62,0xc2,0xdc,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}

// CHECK: vcvtbiasbf162bf8	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x62,0xb4,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	(%rip){1to32}, %zmm30, %ymm3
// CHECK: encoding: [0x62,0xf2,0x8c,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8	(%rip){1to32}, %zmm30, %ymm3

// CHECK: vcvtbiasbf162bf8	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}
// CHECK: encoding: [0x62,0xf2,0xbc,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}

// CHECK: vcvtbiasbf162bf8	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x72,0xcc,0xd9,0x74,0x5a,0x80]
          vcvtbiasbf162bf8	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8s	%xmm2, %xmm6, %xmm11

// CHECK: vcvtbiasbf162bf8s	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf4,0x01,0x74,0xe6]
          vcvtbiasbf162bf8s	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvtbiasbf162bf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb4,0x81,0x74,0xe6]
          vcvtbiasbf162bf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8c,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvtbiasbf162bf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbc,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvtbiasbf162bf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8c,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8s	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvtbiasbf162bf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdc,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvtbiasbf162bf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb4,0x91,0x74,0x62,0x80]
          vcvtbiasbf162bf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	%ymm30, %ymm3, %xmm8
// CHECK: encoding: [0x62,0x15,0xe4,0x28,0x74,0xc6]
          vcvtbiasbf162bf8s	%ymm30, %ymm3, %xmm8

// CHECK: vcvtbiasbf162bf8s	%ymm2, %ymm6, %xmm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8s	%ymm2, %ymm6, %xmm11 {%k1}

// CHECK: vcvtbiasbf162bf8s	%ymm14, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf4,0xa1,0x74,0xe6]
          vcvtbiasbf162bf8s	%ymm14, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	268435456(%rbp,%r14,8), %ymm22, %xmm25
// CHECK: encoding: [0x62,0x25,0xcc,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	268435456(%rbp,%r14,8), %ymm22, %xmm25

// CHECK: vcvtbiasbf162bf8s	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9c,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}

// CHECK: vcvtbiasbf162bf8s	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe4,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	(%rip){1to16}, %ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xec,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8s	(%rip){1to16}, %ymm2, %xmm6

// CHECK: vcvtbiasbf162bf8s	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa4,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}

// CHECK: vcvtbiasbf162bf8s	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf4,0xb1,0x74,0x62,0x80]
          vcvtbiasbf162bf8s	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	%zmm22, %zmm25, %ymm28
// CHECK: encoding: [0x62,0x25,0xb4,0x40,0x74,0xe6]
          vcvtbiasbf162bf8s	%zmm22, %zmm25, %ymm28

// CHECK: vcvtbiasbf162bf8s	%zmm30, %zmm3, %ymm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe4,0x49,0x74,0xc6]
          vcvtbiasbf162bf8s	%zmm30, %zmm3, %ymm8 {%k1}

// CHECK: vcvtbiasbf162bf8s	%zmm2, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8s	%zmm2, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	268435456(%rbp,%r14,8), %zmm14, %ymm17
// CHECK: encoding: [0x62,0xa5,0x8c,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	268435456(%rbp,%r14,8), %zmm14, %ymm17

// CHECK: vcvtbiasbf162bf8s	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdc,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}

// CHECK: vcvtbiasbf162bf8s	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb4,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	(%rip){1to32}, %zmm30, %ymm3
// CHECK: encoding: [0x62,0xf5,0x8c,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8s	(%rip){1to32}, %zmm30, %ymm3

// CHECK: vcvtbiasbf162bf8s	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbc,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}

// CHECK: vcvtbiasbf162bf8s	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0xd9,0x74,0x5a,0x80]
          vcvtbiasbf162bf8s	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcc,0x08,0x18,0xda]
          vcvtbiasbf162hf8	%xmm2, %xmm6, %xmm11

// CHECK: vcvtbiasbf162hf8	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf4,0x01,0x18,0xe6]
          vcvtbiasbf162hf8	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvtbiasbf162hf8	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb4,0x81,0x18,0xe6]
          vcvtbiasbf162hf8	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8c,0x00,0x18,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvtbiasbf162hf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbc,0x09,0x18,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvtbiasbf162hf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0x89,0x18,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8c,0x18,0x18,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvtbiasbf162hf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdc,0x11,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvtbiasbf162hf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb4,0x91,0x18,0x62,0x80]
          vcvtbiasbf162hf8	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	%ymm30, %ymm3, %xmm8
// CHECK: encoding: [0x62,0x15,0xe4,0x28,0x18,0xc6]
          vcvtbiasbf162hf8	%ymm30, %ymm3, %xmm8

// CHECK: vcvtbiasbf162hf8	%ymm2, %ymm6, %xmm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcc,0x29,0x18,0xda]
          vcvtbiasbf162hf8	%ymm2, %ymm6, %xmm11 {%k1}

// CHECK: vcvtbiasbf162hf8	%ymm14, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf4,0xa1,0x18,0xe6]
          vcvtbiasbf162hf8	%ymm14, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	268435456(%rbp,%r14,8), %ymm22, %xmm25
// CHECK: encoding: [0x62,0x25,0xcc,0x20,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	268435456(%rbp,%r14,8), %ymm22, %xmm25

// CHECK: vcvtbiasbf162hf8	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9c,0x21,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}

// CHECK: vcvtbiasbf162hf8	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe4,0xa9,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	(%rip){1to16}, %ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xec,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8	(%rip){1to16}, %ymm2, %xmm6

// CHECK: vcvtbiasbf162hf8	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa4,0x39,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}

// CHECK: vcvtbiasbf162hf8	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf4,0xb1,0x18,0x62,0x80]
          vcvtbiasbf162hf8	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	%zmm22, %zmm25, %ymm28
// CHECK: encoding: [0x62,0x25,0xb4,0x40,0x18,0xe6]
          vcvtbiasbf162hf8	%zmm22, %zmm25, %ymm28

// CHECK: vcvtbiasbf162hf8	%zmm30, %zmm3, %ymm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe4,0x49,0x18,0xc6]
          vcvtbiasbf162hf8	%zmm30, %zmm3, %ymm8 {%k1}

// CHECK: vcvtbiasbf162hf8	%zmm2, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0xc9,0x18,0xda]
          vcvtbiasbf162hf8	%zmm2, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	268435456(%rbp,%r14,8), %zmm14, %ymm17
// CHECK: encoding: [0x62,0xa5,0x8c,0x48,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	268435456(%rbp,%r14,8), %zmm14, %ymm17

// CHECK: vcvtbiasbf162hf8	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdc,0x41,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}

// CHECK: vcvtbiasbf162hf8	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb4,0xc1,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	(%rip){1to32}, %zmm30, %ymm3
// CHECK: encoding: [0x62,0xf5,0x8c,0x50,0x18,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8	(%rip){1to32}, %zmm30, %ymm3

// CHECK: vcvtbiasbf162hf8	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbc,0x59,0x18,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}

// CHECK: vcvtbiasbf162hf8	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0xd9,0x18,0x5a,0x80]
          vcvtbiasbf162hf8	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	%xmm2, %xmm6, %xmm11
// CHECK: encoding: [0x62,0x75,0xcc,0x08,0x1b,0xda]
          vcvtbiasbf162hf8s	%xmm2, %xmm6, %xmm11

// CHECK: vcvtbiasbf162hf8s	%xmm14, %xmm17, %xmm20 {%k1}
// CHECK: encoding: [0x62,0xc5,0xf4,0x01,0x1b,0xe6]
          vcvtbiasbf162hf8s	%xmm14, %xmm17, %xmm20 {%k1}

// CHECK: vcvtbiasbf162hf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x25,0xb4,0x81,0x1b,0xe6]
          vcvtbiasbf162hf8s	%xmm22, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3
// CHECK: encoding: [0x62,0xb5,0x8c,0x00,0x1b,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	268435456(%rbp,%r14,8), %xmm30, %xmm3

// CHECK: vcvtbiasbf162hf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xd5,0xbc,0x09,0x1b,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	291(%r8,%rax,4), %xmm8, %xmm2 {%k1}

// CHECK: vcvtbiasbf162hf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0x89,0x1b,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	-512(,%rbp,2), %xmm6, %xmm11 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	(%rip){1to8}, %xmm14, %xmm17
// CHECK: encoding: [0x62,0xe5,0x8c,0x18,0x1b,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8s	(%rip){1to8}, %xmm14, %xmm17

// CHECK: vcvtbiasbf162hf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}
// CHECK: encoding: [0x62,0xe5,0xdc,0x11,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	1024(%rcx){1to8}, %xmm20, %xmm22 {%k1}

// CHECK: vcvtbiasbf162hf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb4,0x91,0x1b,0x62,0x80]
          vcvtbiasbf162hf8s	-256(%rdx){1to8}, %xmm25, %xmm28 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	%ymm30, %ymm3, %xmm8
// CHECK: encoding: [0x62,0x15,0xe4,0x28,0x1b,0xc6]
          vcvtbiasbf162hf8s	%ymm30, %ymm3, %xmm8

// CHECK: vcvtbiasbf162hf8s	%ymm2, %ymm6, %xmm11 {%k1}
// CHECK: encoding: [0x62,0x75,0xcc,0x29,0x1b,0xda]
          vcvtbiasbf162hf8s	%ymm2, %ymm6, %xmm11 {%k1}

// CHECK: vcvtbiasbf162hf8s	%ymm14, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xc5,0xf4,0xa1,0x1b,0xe6]
          vcvtbiasbf162hf8s	%ymm14, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	268435456(%rbp,%r14,8), %ymm22, %xmm25
// CHECK: encoding: [0x62,0x25,0xcc,0x20,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	268435456(%rbp,%r14,8), %ymm22, %xmm25

// CHECK: vcvtbiasbf162hf8s	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}
// CHECK: encoding: [0x62,0x45,0x9c,0x21,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	291(%r8,%rax,4), %ymm28, %xmm30 {%k1}

// CHECK: vcvtbiasbf162hf8s	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xe4,0xa9,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	-512(,%rbp,2), %ymm3, %xmm8 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	(%rip){1to16}, %ymm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xec,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8s	(%rip){1to16}, %ymm2, %xmm6

// CHECK: vcvtbiasbf162hf8s	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}
// CHECK: encoding: [0x62,0x75,0xa4,0x39,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	1024(%rcx){1to16}, %ymm11, %xmm14 {%k1}

// CHECK: vcvtbiasbf162hf8s	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}
// CHECK: encoding: [0x62,0xe5,0xf4,0xb1,0x1b,0x62,0x80]
          vcvtbiasbf162hf8s	-256(%rdx){1to16}, %ymm17, %xmm20 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	%zmm22, %zmm25, %ymm28
// CHECK: encoding: [0x62,0x25,0xb4,0x40,0x1b,0xe6]
          vcvtbiasbf162hf8s	%zmm22, %zmm25, %ymm28

// CHECK: vcvtbiasbf162hf8s	%zmm30, %zmm3, %ymm8 {%k1}
// CHECK: encoding: [0x62,0x15,0xe4,0x49,0x1b,0xc6]
          vcvtbiasbf162hf8s	%zmm30, %zmm3, %ymm8 {%k1}

// CHECK: vcvtbiasbf162hf8s	%zmm2, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0xc9,0x1b,0xda]
          vcvtbiasbf162hf8s	%zmm2, %zmm6, %ymm11 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	268435456(%rbp,%r14,8), %zmm14, %ymm17
// CHECK: encoding: [0x62,0xa5,0x8c,0x48,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	268435456(%rbp,%r14,8), %zmm14, %ymm17

// CHECK: vcvtbiasbf162hf8s	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}
// CHECK: encoding: [0x62,0xc5,0xdc,0x41,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	291(%r8,%rax,4), %zmm20, %ymm22 {%k1}

// CHECK: vcvtbiasbf162hf8s	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}
// CHECK: encoding: [0x62,0x65,0xb4,0xc1,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	-512(,%rbp,2), %zmm25, %ymm28 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	(%rip){1to32}, %zmm30, %ymm3
// CHECK: encoding: [0x62,0xf5,0x8c,0x50,0x1b,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8s	(%rip){1to32}, %zmm30, %ymm3

// CHECK: vcvtbiasbf162hf8s	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xbc,0x59,0x1b,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	1024(%rcx){1to32}, %zmm8, %ymm2 {%k1}

// CHECK: vcvtbiasbf162hf8s	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}
// CHECK: encoding: [0x62,0x75,0xcc,0xd9,0x1b,0x5a,0x80]
          vcvtbiasbf162hf8s	-256(%rdx){1to32}, %zmm6, %ymm11 {%k1} {z}
