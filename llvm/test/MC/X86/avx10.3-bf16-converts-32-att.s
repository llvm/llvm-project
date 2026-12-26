// RUN: llvm-mc -triple i386 -mattr=+avx10.3 --show-encoding %s | FileCheck %s

// CHECK: vcvtbf162bf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8	%xmm2, %xmm6

// CHECK: vcvtbf162bf8	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x09,0x74,0xfb]
          vcvtbf162bf8	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162bf8	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162bf8x	268435456(%esp,%esi,8), %xmm0
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8x	268435456(%esp,%esi,8), %xmm0

// CHECK: vcvtbf162bf8x	291(%edi,%eax,4), %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x09,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8x	291(%edi,%eax,4), %xmm5 {%k1}

// CHECK: vcvtbf162bf8x	-512(,%ebp,2), %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0x89,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8x	-512(,%ebp,2), %xmm2 {%k1} {z}

// CHECK: vcvtbf162bf8	(%eax){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x18,0x74,0x30]
          vcvtbf162bf8	(%eax){1to8}, %xmm6

// CHECK: vcvtbf162bf8	1024(%ecx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	1024(%ecx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162bf8	-256(%edx){1to8}, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0x99,0x74,0x7a,0x80]
          vcvtbf162bf8	-256(%edx){1to8}, %xmm7 {%k1} {z}

// CHECK: vcvtbf162bf8	%ymm1, %xmm4
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0xe1]
          vcvtbf162bf8	%ymm1, %xmm4

// CHECK: vcvtbf162bf8	%ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x29,0x74,0xe8]
          vcvtbf162bf8	%ymm0, %xmm5 {%k1}

// CHECK: vcvtbf162bf8	%ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xa9,0x74,0xf2]
          vcvtbf162bf8	%ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbf162bf8y	268435456(%esp,%esi,8), %xmm3
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8y	268435456(%esp,%esi,8), %xmm3

// CHECK: vcvtbf162bf8y	291(%edi,%eax,4), %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x29,0x74,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8y	291(%edi,%eax,4), %xmm7 {%k1}

// CHECK: vcvtbf162bf8y	-512(,%ebp,2), %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xa9,0x74,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8y	-512(,%ebp,2), %xmm1 {%k1} {z}

// CHECK: vcvtbf162bf8	(%eax){1to16}, %xmm4
// CHECK: encoding: [0x62,0xf2,0xfe,0x38,0x74,0x20]
          vcvtbf162bf8	(%eax){1to16}, %xmm4

// CHECK: vcvtbf162bf8	1024(%ecx){1to16}, %xmm0 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x39,0x74,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	1024(%ecx){1to16}, %xmm0 {%k1}

// CHECK: vcvtbf162bf8	-256(%edx){1to16}, %xmm5 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xb9,0x74,0x6a,0x80]
          vcvtbf162bf8	-256(%edx){1to16}, %xmm5 {%k1} {z}

// CHECK: vcvtbf162bf8	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8	%zmm2, %ymm6

// CHECK: vcvtbf162bf8	%zmm3, %ymm7 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x49,0x74,0xfb]
          vcvtbf162bf8	%zmm3, %ymm7 {%k1}

// CHECK: vcvtbf162bf8	%zmm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8	%zmm1, %ymm4 {%k1} {z}

// CHECK: vcvtbf162bf8	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf2,0xfe,0x48,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvtbf162bf8	291(%edi,%eax,4), %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x49,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	291(%edi,%eax,4), %ymm5 {%k1}

// CHECK: vcvtbf162bf8	-512(,%ebp,2), %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	-512(,%ebp,2), %ymm2 {%k1} {z}

// CHECK: vcvtbf162bf8	(%eax){1to32}, %ymm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x58,0x74,0x30]
          vcvtbf162bf8	(%eax){1to32}, %ymm6

// CHECK: vcvtbf162bf8	1024(%ecx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	1024(%ecx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162bf8	-256(%edx){1to32}, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xd9,0x74,0x7a,0x80]
          vcvtbf162bf8	-256(%edx){1to32}, %ymm7 {%k1} {z}

// CHECK: vcvtbf162bf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8s	%xmm2, %xmm6

// CHECK: vcvtbf162bf8s	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x74,0xfb]
          vcvtbf162bf8s	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162bf8s	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8s	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162bf8sx	268435456(%esp,%esi,8), %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8sx	268435456(%esp,%esi,8), %xmm0

// CHECK: vcvtbf162bf8sx	291(%edi,%eax,4), %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8sx	291(%edi,%eax,4), %xmm5 {%k1}

// CHECK: vcvtbf162bf8sx	-512(,%ebp,2), %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8sx	-512(,%ebp,2), %xmm2 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%eax){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x74,0x30]
          vcvtbf162bf8s	(%eax){1to8}, %xmm6

// CHECK: vcvtbf162bf8s	1024(%ecx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	1024(%ecx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162bf8s	-256(%edx){1to8}, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x74,0x7a,0x80]
          vcvtbf162bf8s	-256(%edx){1to8}, %xmm7 {%k1} {z}

// CHECK: vcvtbf162bf8s	%ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0xe1]
          vcvtbf162bf8s	%ymm1, %xmm4

// CHECK: vcvtbf162bf8s	%ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x74,0xe8]
          vcvtbf162bf8s	%ymm0, %xmm5 {%k1}

// CHECK: vcvtbf162bf8s	%ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x74,0xf2]
          vcvtbf162bf8s	%ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbf162bf8sy	268435456(%esp,%esi,8), %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8sy	268435456(%esp,%esi,8), %xmm3

// CHECK: vcvtbf162bf8sy	291(%edi,%eax,4), %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x74,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8sy	291(%edi,%eax,4), %xmm7 {%k1}

// CHECK: vcvtbf162bf8sy	-512(,%ebp,2), %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x74,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8sy	-512(,%ebp,2), %xmm1 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%eax){1to16}, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x74,0x20]
          vcvtbf162bf8s	(%eax){1to16}, %xmm4

// CHECK: vcvtbf162bf8s	1024(%ecx){1to16}, %xmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x74,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	1024(%ecx){1to16}, %xmm0 {%k1}

// CHECK: vcvtbf162bf8s	-256(%edx){1to16}, %xmm5 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x74,0x6a,0x80]
          vcvtbf162bf8s	-256(%edx){1to16}, %xmm5 {%k1} {z}

// CHECK: vcvtbf162bf8s	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8s	%zmm2, %ymm6

// CHECK: vcvtbf162bf8s	%zmm3, %ymm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x74,0xfb]
          vcvtbf162bf8s	%zmm3, %ymm7 {%k1}

// CHECK: vcvtbf162bf8s	%zmm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8s	%zmm1, %ymm4 {%k1} {z}

// CHECK: vcvtbf162bf8s	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvtbf162bf8s	291(%edi,%eax,4), %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	291(%edi,%eax,4), %ymm5 {%k1}

// CHECK: vcvtbf162bf8s	-512(,%ebp,2), %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	-512(,%ebp,2), %ymm2 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%eax){1to32}, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x74,0x30]
          vcvtbf162bf8s	(%eax){1to32}, %ymm6

// CHECK: vcvtbf162bf8s	1024(%ecx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	1024(%ecx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162bf8s	-256(%edx){1to32}, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x74,0x7a,0x80]
          vcvtbf162bf8s	-256(%edx){1to32}, %ymm7 {%k1} {z}

// CHECK: vcvtbf162hf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0xf2]
          vcvtbf162hf8	%xmm2, %xmm6

// CHECK: vcvtbf162hf8	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x18,0xfb]
          vcvtbf162hf8	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162hf8	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x18,0xe1]
          vcvtbf162hf8	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162hf8x	268435456(%esp,%esi,8), %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8x	268435456(%esp,%esi,8), %xmm0

// CHECK: vcvtbf162hf8x	291(%edi,%eax,4), %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x18,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8x	291(%edi,%eax,4), %xmm5 {%k1}

// CHECK: vcvtbf162hf8x	-512(,%ebp,2), %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8x	-512(,%ebp,2), %xmm2 {%k1} {z}

// CHECK: vcvtbf162hf8	(%eax){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x18,0x30]
          vcvtbf162hf8	(%eax){1to8}, %xmm6

// CHECK: vcvtbf162hf8	1024(%ecx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	1024(%ecx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162hf8	-256(%edx){1to8}, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x18,0x7a,0x80]
          vcvtbf162hf8	-256(%edx){1to8}, %xmm7 {%k1} {z}

// CHECK: vcvtbf162hf8	%ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0xe1]
          vcvtbf162hf8	%ymm1, %xmm4

// CHECK: vcvtbf162hf8	%ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x18,0xe8]
          vcvtbf162hf8	%ymm0, %xmm5 {%k1}

// CHECK: vcvtbf162hf8	%ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x18,0xf2]
          vcvtbf162hf8	%ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbf162hf8y	268435456(%esp,%esi,8), %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8y	268435456(%esp,%esi,8), %xmm3

// CHECK: vcvtbf162hf8y	291(%edi,%eax,4), %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x18,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8y	291(%edi,%eax,4), %xmm7 {%k1}

// CHECK: vcvtbf162hf8y	-512(,%ebp,2), %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x18,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8y	-512(,%ebp,2), %xmm1 {%k1} {z}

// CHECK: vcvtbf162hf8	(%eax){1to16}, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x18,0x20]
          vcvtbf162hf8	(%eax){1to16}, %xmm4

// CHECK: vcvtbf162hf8	1024(%ecx){1to16}, %xmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x18,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	1024(%ecx){1to16}, %xmm0 {%k1}

// CHECK: vcvtbf162hf8	-256(%edx){1to16}, %xmm5 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x18,0x6a,0x80]
          vcvtbf162hf8	-256(%edx){1to16}, %xmm5 {%k1} {z}

// CHECK: vcvtbf162hf8	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x18,0xf2]
          vcvtbf162hf8	%zmm2, %ymm6

// CHECK: vcvtbf162hf8	%zmm3, %ymm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x18,0xfb]
          vcvtbf162hf8	%zmm3, %ymm7 {%k1}

// CHECK: vcvtbf162hf8	%zmm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x18,0xe1]
          vcvtbf162hf8	%zmm1, %ymm4 {%k1} {z}

// CHECK: vcvtbf162hf8	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x18,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvtbf162hf8	291(%edi,%eax,4), %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x18,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	291(%edi,%eax,4), %ymm5 {%k1}

// CHECK: vcvtbf162hf8	-512(,%ebp,2), %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	-512(,%ebp,2), %ymm2 {%k1} {z}

// CHECK: vcvtbf162hf8	(%eax){1to32}, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x18,0x30]
          vcvtbf162hf8	(%eax){1to32}, %ymm6

// CHECK: vcvtbf162hf8	1024(%ecx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	1024(%ecx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162hf8	-256(%edx){1to32}, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x18,0x7a,0x80]
          vcvtbf162hf8	-256(%edx){1to32}, %ymm7 {%k1} {z}

// CHECK: vcvtbf162hf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0xf2]
          vcvtbf162hf8s	%xmm2, %xmm6

// CHECK: vcvtbf162hf8s	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x1b,0xfb]
          vcvtbf162hf8s	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162hf8s	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x1b,0xe1]
          vcvtbf162hf8s	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162hf8sx	268435456(%esp,%esi,8), %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8sx	268435456(%esp,%esi,8), %xmm0

// CHECK: vcvtbf162hf8sx	291(%edi,%eax,4), %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x1b,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8sx	291(%edi,%eax,4), %xmm5 {%k1}

// CHECK: vcvtbf162hf8sx	-512(,%ebp,2), %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8sx	-512(,%ebp,2), %xmm2 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%eax){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x1b,0x30]
          vcvtbf162hf8s	(%eax){1to8}, %xmm6

// CHECK: vcvtbf162hf8s	1024(%ecx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	1024(%ecx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162hf8s	-256(%edx){1to8}, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x1b,0x7a,0x80]
          vcvtbf162hf8s	-256(%edx){1to8}, %xmm7 {%k1} {z}

// CHECK: vcvtbf162hf8s	%ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0xe1]
          vcvtbf162hf8s	%ymm1, %xmm4

// CHECK: vcvtbf162hf8s	%ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x1b,0xe8]
          vcvtbf162hf8s	%ymm0, %xmm5 {%k1}

// CHECK: vcvtbf162hf8s	%ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x1b,0xf2]
          vcvtbf162hf8s	%ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbf162hf8sy	268435456(%esp,%esi,8), %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8sy	268435456(%esp,%esi,8), %xmm3

// CHECK: vcvtbf162hf8sy	291(%edi,%eax,4), %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x1b,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8sy	291(%edi,%eax,4), %xmm7 {%k1}

// CHECK: vcvtbf162hf8sy	-512(,%ebp,2), %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x1b,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8sy	-512(,%ebp,2), %xmm1 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%eax){1to16}, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x1b,0x20]
          vcvtbf162hf8s	(%eax){1to16}, %xmm4

// CHECK: vcvtbf162hf8s	1024(%ecx){1to16}, %xmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x1b,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	1024(%ecx){1to16}, %xmm0 {%k1}

// CHECK: vcvtbf162hf8s	-256(%edx){1to16}, %xmm5 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x1b,0x6a,0x80]
          vcvtbf162hf8s	-256(%edx){1to16}, %xmm5 {%k1} {z}

// CHECK: vcvtbf162hf8s	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x1b,0xf2]
          vcvtbf162hf8s	%zmm2, %ymm6

// CHECK: vcvtbf162hf8s	%zmm3, %ymm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x1b,0xfb]
          vcvtbf162hf8s	%zmm3, %ymm7 {%k1}

// CHECK: vcvtbf162hf8s	%zmm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x1b,0xe1]
          vcvtbf162hf8s	%zmm1, %ymm4 {%k1} {z}

// CHECK: vcvtbf162hf8s	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x1b,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvtbf162hf8s	291(%edi,%eax,4), %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x1b,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	291(%edi,%eax,4), %ymm5 {%k1}

// CHECK: vcvtbf162hf8s	-512(,%ebp,2), %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	-512(,%ebp,2), %ymm2 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%eax){1to32}, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x1b,0x30]
          vcvtbf162hf8s	(%eax){1to32}, %ymm6

// CHECK: vcvtbf162hf8s	1024(%ecx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	1024(%ecx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162hf8s	-256(%edx){1to32}, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x1b,0x7a,0x80]
          vcvtbf162hf8s	-256(%edx){1to32}, %ymm7 {%k1} {z}

// CHECK: vcvtbf162uf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0xf2]
          vcvtbf162uf8	%xmm2, %xmm6

// CHECK: vcvtbf162uf8	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x16,0xfb]
          vcvtbf162uf8	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162uf8	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x16,0xe1]
          vcvtbf162uf8	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162uf8x	268435456(%esp,%esi,8), %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8x	268435456(%esp,%esi,8), %xmm0

// CHECK: vcvtbf162uf8x	291(%edi,%eax,4), %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x16,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8x	291(%edi,%eax,4), %xmm5 {%k1}

// CHECK: vcvtbf162uf8x	-512(,%ebp,2), %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x16,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8x	-512(,%ebp,2), %xmm2 {%k1} {z}

// CHECK: vcvtbf162uf8	(%eax){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x16,0x30]
          vcvtbf162uf8	(%eax){1to8}, %xmm6

// CHECK: vcvtbf162uf8	1024(%ecx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	1024(%ecx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162uf8	-256(%edx){1to8}, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x16,0x7a,0x80]
          vcvtbf162uf8	-256(%edx){1to8}, %xmm7 {%k1} {z}

// CHECK: vcvtbf162uf8	%ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0xe1]
          vcvtbf162uf8	%ymm1, %xmm4

// CHECK: vcvtbf162uf8	%ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x16,0xe8]
          vcvtbf162uf8	%ymm0, %xmm5 {%k1}

// CHECK: vcvtbf162uf8	%ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x16,0xf2]
          vcvtbf162uf8	%ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbf162uf8y	268435456(%esp,%esi,8), %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8y	268435456(%esp,%esi,8), %xmm3

// CHECK: vcvtbf162uf8y	291(%edi,%eax,4), %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x16,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8y	291(%edi,%eax,4), %xmm7 {%k1}

// CHECK: vcvtbf162uf8y	-512(,%ebp,2), %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x16,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8y	-512(,%ebp,2), %xmm1 {%k1} {z}

// CHECK: vcvtbf162uf8	(%eax){1to16}, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x16,0x20]
          vcvtbf162uf8	(%eax){1to16}, %xmm4

// CHECK: vcvtbf162uf8	1024(%ecx){1to16}, %xmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x16,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	1024(%ecx){1to16}, %xmm0 {%k1}

// CHECK: vcvtbf162uf8	-256(%edx){1to16}, %xmm5 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x16,0x6a,0x80]
          vcvtbf162uf8	-256(%edx){1to16}, %xmm5 {%k1} {z}

// CHECK: vcvtbf162uf8	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x16,0xf2]
          vcvtbf162uf8	%zmm2, %ymm6

// CHECK: vcvtbf162uf8	%zmm3, %ymm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x16,0xfb]
          vcvtbf162uf8	%zmm3, %ymm7 {%k1}

// CHECK: vcvtbf162uf8	%zmm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x16,0xe1]
          vcvtbf162uf8	%zmm1, %ymm4 {%k1} {z}

// CHECK: vcvtbf162uf8	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x16,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvtbf162uf8	291(%edi,%eax,4), %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x16,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	291(%edi,%eax,4), %ymm5 {%k1}

// CHECK: vcvtbf162uf8	-512(,%ebp,2), %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x16,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	-512(,%ebp,2), %ymm2 {%k1} {z}

// CHECK: vcvtbf162uf8	(%eax){1to32}, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x16,0x30]
          vcvtbf162uf8	(%eax){1to32}, %ymm6

// CHECK: vcvtbf162uf8	1024(%ecx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	1024(%ecx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162uf8	-256(%edx){1to32}, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x16,0x7a,0x80]
          vcvtbf162uf8	-256(%edx){1to32}, %ymm7 {%k1} {z}

// CHECK: vcvtbf162uf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0xf2]
          vcvtbf162uf8s	%xmm2, %xmm6

// CHECK: vcvtbf162uf8s	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x17,0xfb]
          vcvtbf162uf8s	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162uf8s	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x17,0xe1]
          vcvtbf162uf8s	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162uf8sx	268435456(%esp,%esi,8), %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8sx	268435456(%esp,%esi,8), %xmm0

// CHECK: vcvtbf162uf8sx	291(%edi,%eax,4), %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x17,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8sx	291(%edi,%eax,4), %xmm5 {%k1}

// CHECK: vcvtbf162uf8sx	-512(,%ebp,2), %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x17,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8sx	-512(,%ebp,2), %xmm2 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%eax){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x17,0x30]
          vcvtbf162uf8s	(%eax){1to8}, %xmm6

// CHECK: vcvtbf162uf8s	1024(%ecx){1to8}, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	1024(%ecx){1to8}, %xmm3 {%k1}

// CHECK: vcvtbf162uf8s	-256(%edx){1to8}, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x17,0x7a,0x80]
          vcvtbf162uf8s	-256(%edx){1to8}, %xmm7 {%k1} {z}

// CHECK: vcvtbf162uf8s	%ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0xe1]
          vcvtbf162uf8s	%ymm1, %xmm4

// CHECK: vcvtbf162uf8s	%ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x17,0xe8]
          vcvtbf162uf8s	%ymm0, %xmm5 {%k1}

// CHECK: vcvtbf162uf8s	%ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x17,0xf2]
          vcvtbf162uf8s	%ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbf162uf8sy	268435456(%esp,%esi,8), %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8sy	268435456(%esp,%esi,8), %xmm3

// CHECK: vcvtbf162uf8sy	291(%edi,%eax,4), %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x17,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8sy	291(%edi,%eax,4), %xmm7 {%k1}

// CHECK: vcvtbf162uf8sy	-512(,%ebp,2), %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x17,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8sy	-512(,%ebp,2), %xmm1 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%eax){1to16}, %xmm4
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x17,0x20]
          vcvtbf162uf8s	(%eax){1to16}, %xmm4

// CHECK: vcvtbf162uf8s	1024(%ecx){1to16}, %xmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x17,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	1024(%ecx){1to16}, %xmm0 {%k1}

// CHECK: vcvtbf162uf8s	-256(%edx){1to16}, %xmm5 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x17,0x6a,0x80]
          vcvtbf162uf8s	-256(%edx){1to16}, %xmm5 {%k1} {z}

// CHECK: vcvtbf162uf8s	%zmm2, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x17,0xf2]
          vcvtbf162uf8s	%zmm2, %ymm6

// CHECK: vcvtbf162uf8s	%zmm3, %ymm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x17,0xfb]
          vcvtbf162uf8s	%zmm3, %ymm7 {%k1}

// CHECK: vcvtbf162uf8s	%zmm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x17,0xe1]
          vcvtbf162uf8s	%zmm1, %ymm4 {%k1} {z}

// CHECK: vcvtbf162uf8s	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x17,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvtbf162uf8s	291(%edi,%eax,4), %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x17,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	291(%edi,%eax,4), %ymm5 {%k1}

// CHECK: vcvtbf162uf8s	-512(,%ebp,2), %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x17,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	-512(,%ebp,2), %ymm2 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%eax){1to32}, %ymm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x17,0x30]
          vcvtbf162uf8s	(%eax){1to32}, %ymm6

// CHECK: vcvtbf162uf8s	1024(%ecx){1to32}, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	1024(%ecx){1to32}, %ymm3 {%k1}

// CHECK: vcvtbf162uf8s	-256(%edx){1to32}, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x17,0x7a,0x80]
          vcvtbf162uf8s	-256(%edx){1to32}, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162bf8	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf2,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8	%xmm2, %xmm6, %xmm3

// CHECK: vcvt2bf162bf8	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf2,0xf7,0x09,0x74,0xe7]
          vcvt2bf162bf8	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvt2bf162bf8	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xd7,0x89,0x74,0xd0]
          vcvt2bf162bf8	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvt2bf162bf8	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf2,0xcf,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvt2bf162bf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf2,0xc7,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvt2bf162bf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xdf,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvt2bf162bf8	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf2,0xd7,0x18,0x74,0x10]
          vcvt2bf162bf8	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvt2bf162bf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xcf,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvt2bf162bf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xc7,0x99,0x74,0x4a,0x80]
          vcvt2bf162bf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvt2bf162bf8	%ymm4, %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf2,0xff,0x28,0x74,0xec]
          vcvt2bf162bf8	%ymm4, %ymm0, %ymm5

// CHECK: vcvt2bf162bf8	%ymm2, %ymm6, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8	%ymm2, %ymm6, %ymm3 {%k1}

// CHECK: vcvt2bf162bf8	%ymm7, %ymm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xf7,0xa9,0x74,0xe7]
          vcvt2bf162bf8	%ymm7, %ymm1, %ymm4 {%k1} {z}

// CHECK: vcvt2bf162bf8	268435456(%esp,%esi,8), %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf2,0xff,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	268435456(%esp,%esi,8), %ymm0, %ymm5

// CHECK: vcvt2bf162bf8	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}
// CHECK: encoding: [0x62,0xf2,0xef,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}

// CHECK: vcvt2bf162bf8	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xe7,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162bf8	(%eax){1to16}, %ymm1, %ymm4
// CHECK: encoding: [0x62,0xf2,0xf7,0x38,0x74,0x20]
          vcvt2bf162bf8	(%eax){1to16}, %ymm1, %ymm4

// CHECK: vcvt2bf162bf8	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xff,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}

// CHECK: vcvt2bf162bf8	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xef,0xb9,0x74,0x72,0x80]
          vcvt2bf162bf8	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}

// CHECK: vcvt2bf162bf8	%zmm3, %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf2,0xc7,0x48,0x74,0xcb]
          vcvt2bf162bf8	%zmm3, %zmm7, %zmm1

// CHECK: vcvt2bf162bf8	%zmm4, %zmm0, %zmm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xff,0x49,0x74,0xec]
          vcvt2bf162bf8	%zmm4, %zmm0, %zmm5 {%k1}

// CHECK: vcvt2bf162bf8	%zmm2, %zmm6, %zmm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8	%zmm2, %zmm6, %zmm3 {%k1} {z}

// CHECK: vcvt2bf162bf8	268435456(%esp,%esi,8), %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf2,0xc7,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	268435456(%esp,%esi,8), %zmm7, %zmm1

// CHECK: vcvt2bf162bf8	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}
// CHECK: encoding: [0x62,0xf2,0xdf,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}

// CHECK: vcvt2bf162bf8	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xd7,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}

// CHECK: vcvt2bf162bf8	(%eax){1to32}, %zmm6, %zmm3
// CHECK: encoding: [0x62,0xf2,0xcf,0x58,0x74,0x18]
          vcvt2bf162bf8	(%eax){1to32}, %zmm6, %zmm3

// CHECK: vcvt2bf162bf8	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}
// CHECK: encoding: [0x62,0xf2,0xc7,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}

// CHECK: vcvt2bf162bf8	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xdf,0xd9,0x74,0x42,0x80]
          vcvt2bf162bf8	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}

// CHECK: vcvt2bf162bf8s	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8s	%xmm2, %xmm6, %xmm3

// CHECK: vcvt2bf162bf8s	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x74,0xe7]
          vcvt2bf162bf8s	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvt2bf162bf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x74,0xd0]
          vcvt2bf162bf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvt2bf162bf8s	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvt2bf162bf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvt2bf162bf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvt2bf162bf8s	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x74,0x10]
          vcvt2bf162bf8s	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvt2bf162bf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvt2bf162bf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x74,0x4a,0x80]
          vcvt2bf162bf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvt2bf162bf8s	%ymm4, %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x74,0xec]
          vcvt2bf162bf8s	%ymm4, %ymm0, %ymm5

// CHECK: vcvt2bf162bf8s	%ymm2, %ymm6, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8s	%ymm2, %ymm6, %ymm3 {%k1}

// CHECK: vcvt2bf162bf8s	%ymm7, %ymm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x74,0xe7]
          vcvt2bf162bf8s	%ymm7, %ymm1, %ymm4 {%k1} {z}

// CHECK: vcvt2bf162bf8s	268435456(%esp,%esi,8), %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	268435456(%esp,%esi,8), %ymm0, %ymm5

// CHECK: vcvt2bf162bf8s	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}

// CHECK: vcvt2bf162bf8s	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162bf8s	(%eax){1to16}, %ymm1, %ymm4
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x74,0x20]
          vcvt2bf162bf8s	(%eax){1to16}, %ymm1, %ymm4

// CHECK: vcvt2bf162bf8s	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}

// CHECK: vcvt2bf162bf8s	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x74,0x72,0x80]
          vcvt2bf162bf8s	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}

// CHECK: vcvt2bf162bf8s	%zmm3, %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x74,0xcb]
          vcvt2bf162bf8s	%zmm3, %zmm7, %zmm1

// CHECK: vcvt2bf162bf8s	%zmm4, %zmm0, %zmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x74,0xec]
          vcvt2bf162bf8s	%zmm4, %zmm0, %zmm5 {%k1}

// CHECK: vcvt2bf162bf8s	%zmm2, %zmm6, %zmm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8s	%zmm2, %zmm6, %zmm3 {%k1} {z}

// CHECK: vcvt2bf162bf8s	268435456(%esp,%esi,8), %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	268435456(%esp,%esi,8), %zmm7, %zmm1

// CHECK: vcvt2bf162bf8s	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}

// CHECK: vcvt2bf162bf8s	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}

// CHECK: vcvt2bf162bf8s	(%eax){1to32}, %zmm6, %zmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x74,0x18]
          vcvt2bf162bf8s	(%eax){1to32}, %zmm6, %zmm3

// CHECK: vcvt2bf162bf8s	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}

// CHECK: vcvt2bf162bf8s	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x74,0x42,0x80]
          vcvt2bf162bf8s	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}

// CHECK: vcvt2bf162hf8	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x18,0xda]
          vcvt2bf162hf8	%xmm2, %xmm6, %xmm3

// CHECK: vcvt2bf162hf8	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x18,0xe7]
          vcvt2bf162hf8	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvt2bf162hf8	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x18,0xd0]
          vcvt2bf162hf8	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvt2bf162hf8	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x18,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvt2bf162hf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x18,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvt2bf162hf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvt2bf162hf8	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x18,0x10]
          vcvt2bf162hf8	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvt2bf162hf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvt2bf162hf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x18,0x4a,0x80]
          vcvt2bf162hf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvt2bf162hf8	%ymm4, %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x18,0xec]
          vcvt2bf162hf8	%ymm4, %ymm0, %ymm5

// CHECK: vcvt2bf162hf8	%ymm2, %ymm6, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x18,0xda]
          vcvt2bf162hf8	%ymm2, %ymm6, %ymm3 {%k1}

// CHECK: vcvt2bf162hf8	%ymm7, %ymm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x18,0xe7]
          vcvt2bf162hf8	%ymm7, %ymm1, %ymm4 {%k1} {z}

// CHECK: vcvt2bf162hf8	268435456(%esp,%esi,8), %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x18,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	268435456(%esp,%esi,8), %ymm0, %ymm5

// CHECK: vcvt2bf162hf8	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x18,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}

// CHECK: vcvt2bf162hf8	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x18,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162hf8	(%eax){1to16}, %ymm1, %ymm4
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x18,0x20]
          vcvt2bf162hf8	(%eax){1to16}, %ymm1, %ymm4

// CHECK: vcvt2bf162hf8	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x18,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}

// CHECK: vcvt2bf162hf8	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x18,0x72,0x80]
          vcvt2bf162hf8	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}

// CHECK: vcvt2bf162hf8	%zmm3, %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x18,0xcb]
          vcvt2bf162hf8	%zmm3, %zmm7, %zmm1

// CHECK: vcvt2bf162hf8	%zmm4, %zmm0, %zmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x18,0xec]
          vcvt2bf162hf8	%zmm4, %zmm0, %zmm5 {%k1}

// CHECK: vcvt2bf162hf8	%zmm2, %zmm6, %zmm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x18,0xda]
          vcvt2bf162hf8	%zmm2, %zmm6, %zmm3 {%k1} {z}

// CHECK: vcvt2bf162hf8	268435456(%esp,%esi,8), %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x18,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	268435456(%esp,%esi,8), %zmm7, %zmm1

// CHECK: vcvt2bf162hf8	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x18,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}

// CHECK: vcvt2bf162hf8	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}

// CHECK: vcvt2bf162hf8	(%eax){1to32}, %zmm6, %zmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x18,0x18]
          vcvt2bf162hf8	(%eax){1to32}, %zmm6, %zmm3

// CHECK: vcvt2bf162hf8	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x18,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}

// CHECK: vcvt2bf162hf8	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x18,0x42,0x80]
          vcvt2bf162hf8	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}

// CHECK: vcvt2bf162hf8s	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x1b,0xda]
          vcvt2bf162hf8s	%xmm2, %xmm6, %xmm3

// CHECK: vcvt2bf162hf8s	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x1b,0xe7]
          vcvt2bf162hf8s	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvt2bf162hf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x1b,0xd0]
          vcvt2bf162hf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvt2bf162hf8s	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x1b,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvt2bf162hf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x1b,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvt2bf162hf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvt2bf162hf8s	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x1b,0x10]
          vcvt2bf162hf8s	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvt2bf162hf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvt2bf162hf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x1b,0x4a,0x80]
          vcvt2bf162hf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvt2bf162hf8s	%ymm4, %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1b,0xec]
          vcvt2bf162hf8s	%ymm4, %ymm0, %ymm5

// CHECK: vcvt2bf162hf8s	%ymm2, %ymm6, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x1b,0xda]
          vcvt2bf162hf8s	%ymm2, %ymm6, %ymm3 {%k1}

// CHECK: vcvt2bf162hf8s	%ymm7, %ymm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x1b,0xe7]
          vcvt2bf162hf8s	%ymm7, %ymm1, %ymm4 {%k1} {z}

// CHECK: vcvt2bf162hf8s	268435456(%esp,%esi,8), %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1b,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	268435456(%esp,%esi,8), %ymm0, %ymm5

// CHECK: vcvt2bf162hf8s	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x1b,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}

// CHECK: vcvt2bf162hf8s	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x1b,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162hf8s	(%eax){1to16}, %ymm1, %ymm4
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x1b,0x20]
          vcvt2bf162hf8s	(%eax){1to16}, %ymm1, %ymm4

// CHECK: vcvt2bf162hf8s	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x1b,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}

// CHECK: vcvt2bf162hf8s	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x1b,0x72,0x80]
          vcvt2bf162hf8s	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}

// CHECK: vcvt2bf162hf8s	%zmm3, %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x1b,0xcb]
          vcvt2bf162hf8s	%zmm3, %zmm7, %zmm1

// CHECK: vcvt2bf162hf8s	%zmm4, %zmm0, %zmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x1b,0xec]
          vcvt2bf162hf8s	%zmm4, %zmm0, %zmm5 {%k1}

// CHECK: vcvt2bf162hf8s	%zmm2, %zmm6, %zmm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x1b,0xda]
          vcvt2bf162hf8s	%zmm2, %zmm6, %zmm3 {%k1} {z}

// CHECK: vcvt2bf162hf8s	268435456(%esp,%esi,8), %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x1b,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	268435456(%esp,%esi,8), %zmm7, %zmm1

// CHECK: vcvt2bf162hf8s	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x1b,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}

// CHECK: vcvt2bf162hf8s	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}

// CHECK: vcvt2bf162hf8s	(%eax){1to32}, %zmm6, %zmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x1b,0x18]
          vcvt2bf162hf8s	(%eax){1to32}, %zmm6, %zmm3

// CHECK: vcvt2bf162hf8s	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x1b,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}

// CHECK: vcvt2bf162hf8s	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x1b,0x42,0x80]
          vcvt2bf162hf8s	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}

// CHECK: vcvt2bf162uf8	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x16,0xda]
          vcvt2bf162uf8	%xmm2, %xmm6, %xmm3

// CHECK: vcvt2bf162uf8	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x16,0xe7]
          vcvt2bf162uf8	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvt2bf162uf8	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x16,0xd0]
          vcvt2bf162uf8	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvt2bf162uf8	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x16,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvt2bf162uf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x16,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvt2bf162uf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x16,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvt2bf162uf8	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x16,0x10]
          vcvt2bf162uf8	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvt2bf162uf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvt2bf162uf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x16,0x4a,0x80]
          vcvt2bf162uf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvt2bf162uf8	%ymm4, %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x16,0xec]
          vcvt2bf162uf8	%ymm4, %ymm0, %ymm5

// CHECK: vcvt2bf162uf8	%ymm2, %ymm6, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x16,0xda]
          vcvt2bf162uf8	%ymm2, %ymm6, %ymm3 {%k1}

// CHECK: vcvt2bf162uf8	%ymm7, %ymm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x16,0xe7]
          vcvt2bf162uf8	%ymm7, %ymm1, %ymm4 {%k1} {z}

// CHECK: vcvt2bf162uf8	268435456(%esp,%esi,8), %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x16,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	268435456(%esp,%esi,8), %ymm0, %ymm5

// CHECK: vcvt2bf162uf8	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x16,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}

// CHECK: vcvt2bf162uf8	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x16,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162uf8	(%eax){1to16}, %ymm1, %ymm4
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x16,0x20]
          vcvt2bf162uf8	(%eax){1to16}, %ymm1, %ymm4

// CHECK: vcvt2bf162uf8	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x16,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}

// CHECK: vcvt2bf162uf8	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x16,0x72,0x80]
          vcvt2bf162uf8	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}

// CHECK: vcvt2bf162uf8	%zmm3, %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x16,0xcb]
          vcvt2bf162uf8	%zmm3, %zmm7, %zmm1

// CHECK: vcvt2bf162uf8	%zmm4, %zmm0, %zmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x16,0xec]
          vcvt2bf162uf8	%zmm4, %zmm0, %zmm5 {%k1}

// CHECK: vcvt2bf162uf8	%zmm2, %zmm6, %zmm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x16,0xda]
          vcvt2bf162uf8	%zmm2, %zmm6, %zmm3 {%k1} {z}

// CHECK: vcvt2bf162uf8	268435456(%esp,%esi,8), %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x16,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	268435456(%esp,%esi,8), %zmm7, %zmm1

// CHECK: vcvt2bf162uf8	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x16,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}

// CHECK: vcvt2bf162uf8	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x16,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}

// CHECK: vcvt2bf162uf8	(%eax){1to32}, %zmm6, %zmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x16,0x18]
          vcvt2bf162uf8	(%eax){1to32}, %zmm6, %zmm3

// CHECK: vcvt2bf162uf8	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x16,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}

// CHECK: vcvt2bf162uf8	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x16,0x42,0x80]
          vcvt2bf162uf8	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}

// CHECK: vcvt2bf162uf8s	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x17,0xda]
          vcvt2bf162uf8s	%xmm2, %xmm6, %xmm3

// CHECK: vcvt2bf162uf8s	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x17,0xe7]
          vcvt2bf162uf8s	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvt2bf162uf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x17,0xd0]
          vcvt2bf162uf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvt2bf162uf8s	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x17,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvt2bf162uf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x17,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvt2bf162uf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x17,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvt2bf162uf8s	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x17,0x10]
          vcvt2bf162uf8s	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvt2bf162uf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvt2bf162uf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x17,0x4a,0x80]
          vcvt2bf162uf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvt2bf162uf8s	%ymm4, %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x17,0xec]
          vcvt2bf162uf8s	%ymm4, %ymm0, %ymm5

// CHECK: vcvt2bf162uf8s	%ymm2, %ymm6, %ymm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x17,0xda]
          vcvt2bf162uf8s	%ymm2, %ymm6, %ymm3 {%k1}

// CHECK: vcvt2bf162uf8s	%ymm7, %ymm1, %ymm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x17,0xe7]
          vcvt2bf162uf8s	%ymm7, %ymm1, %ymm4 {%k1} {z}

// CHECK: vcvt2bf162uf8s	268435456(%esp,%esi,8), %ymm0, %ymm5
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x17,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	268435456(%esp,%esi,8), %ymm0, %ymm5

// CHECK: vcvt2bf162uf8s	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x17,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	291(%edi,%eax,4), %ymm2, %ymm6 {%k1}

// CHECK: vcvt2bf162uf8s	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x17,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	-512(,%ebp,2), %ymm3, %ymm7 {%k1} {z}

// CHECK: vcvt2bf162uf8s	(%eax){1to16}, %ymm1, %ymm4
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x17,0x20]
          vcvt2bf162uf8s	(%eax){1to16}, %ymm1, %ymm4

// CHECK: vcvt2bf162uf8s	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x17,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	1024(%ecx){1to16}, %ymm0, %ymm5 {%k1}

// CHECK: vcvt2bf162uf8s	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x17,0x72,0x80]
          vcvt2bf162uf8s	-256(%edx){1to16}, %ymm2, %ymm6 {%k1} {z}

// CHECK: vcvt2bf162uf8s	%zmm3, %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x17,0xcb]
          vcvt2bf162uf8s	%zmm3, %zmm7, %zmm1

// CHECK: vcvt2bf162uf8s	%zmm4, %zmm0, %zmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x17,0xec]
          vcvt2bf162uf8s	%zmm4, %zmm0, %zmm5 {%k1}

// CHECK: vcvt2bf162uf8s	%zmm2, %zmm6, %zmm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x17,0xda]
          vcvt2bf162uf8s	%zmm2, %zmm6, %zmm3 {%k1} {z}

// CHECK: vcvt2bf162uf8s	268435456(%esp,%esi,8), %zmm7, %zmm1
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x17,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	268435456(%esp,%esi,8), %zmm7, %zmm1

// CHECK: vcvt2bf162uf8s	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x17,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	291(%edi,%eax,4), %zmm4, %zmm0 {%k1}

// CHECK: vcvt2bf162uf8s	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x17,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	-512(,%ebp,2), %zmm5, %zmm2 {%k1} {z}

// CHECK: vcvt2bf162uf8s	(%eax){1to32}, %zmm6, %zmm3
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x17,0x18]
          vcvt2bf162uf8s	(%eax){1to32}, %zmm6, %zmm3

// CHECK: vcvt2bf162uf8s	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x17,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	1024(%ecx){1to32}, %zmm7, %zmm1 {%k1}

// CHECK: vcvt2bf162uf8s	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x17,0x42,0x80]
          vcvt2bf162uf8s	-256(%edx){1to32}, %zmm4, %zmm0 {%k1} {z}

// CHECK: vcvtbf162bf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8x	%xmm2, %xmm6

// CHECK: vcvtbf162bf8	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x09,0x74,0xfb]
          vcvtbf162bf8x	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162bf8	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8x	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162bf8	(%eax){1to8}, %xmm0
// CHECK: encoding: [0x62,0xf2,0xfe,0x18,0x74,0x00]
          vcvtbf162bf8x	(%eax){1to8}, %xmm0

// CHECK: vcvtbf162bf8	1024(%ecx){1to8}, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x19,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvtbf162bf8x	1024(%ecx){1to8}, %xmm5 {%k1}

// CHECK: vcvtbf162bf8	-256(%edx){1to8}, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0x99,0x74,0x52,0x80]
          vcvtbf162bf8x	-256(%edx){1to8}, %xmm2 {%k1} {z}

// CHECK: vcvtbf162bf8	%ymm6, %xmm3
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0xde]
          vcvtbf162bf8y	%ymm6, %xmm3

// CHECK: vcvtbf162bf8	%ymm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x29,0x74,0xcf]
          vcvtbf162bf8y	%ymm7, %xmm1 {%k1}

// CHECK: vcvtbf162bf8	%ymm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xa9,0x74,0xc4]
          vcvtbf162bf8y	%ymm4, %xmm0 {%k1} {z}

// CHECK: vcvtbf162bf8	(%eax){1to16}, %xmm5
// CHECK: encoding: [0x62,0xf2,0xfe,0x38,0x74,0x28]
          vcvtbf162bf8y	(%eax){1to16}, %xmm5

// CHECK: vcvtbf162bf8	1024(%ecx){1to16}, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfe,0x39,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvtbf162bf8y	1024(%ecx){1to16}, %xmm2 {%k1}

// CHECK: vcvtbf162bf8	-256(%edx){1to16}, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xfe,0xb9,0x74,0x72,0x80]
          vcvtbf162bf8y	-256(%edx){1to16}, %xmm6 {%k1} {z}

// CHECK: vcvtbf162bf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8sx	%xmm2, %xmm6

// CHECK: vcvtbf162bf8s	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x74,0xfb]
          vcvtbf162bf8sx	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162bf8s	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8sx	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%eax){1to8}, %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x74,0x00]
          vcvtbf162bf8sx	(%eax){1to8}, %xmm0

// CHECK: vcvtbf162bf8s	1024(%ecx){1to8}, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvtbf162bf8sx	1024(%ecx){1to8}, %xmm5 {%k1}

// CHECK: vcvtbf162bf8s	-256(%edx){1to8}, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x74,0x52,0x80]
          vcvtbf162bf8sx	-256(%edx){1to8}, %xmm2 {%k1} {z}

// CHECK: vcvtbf162bf8s	%ymm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0xde]
          vcvtbf162bf8sy	%ymm6, %xmm3

// CHECK: vcvtbf162bf8s	%ymm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x74,0xcf]
          vcvtbf162bf8sy	%ymm7, %xmm1 {%k1}

// CHECK: vcvtbf162bf8s	%ymm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x74,0xc4]
          vcvtbf162bf8sy	%ymm4, %xmm0 {%k1} {z}

// CHECK: vcvtbf162bf8s	(%eax){1to16}, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x74,0x28]
          vcvtbf162bf8sy	(%eax){1to16}, %xmm5

// CHECK: vcvtbf162bf8s	1024(%ecx){1to16}, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvtbf162bf8sy	1024(%ecx){1to16}, %xmm2 {%k1}

// CHECK: vcvtbf162bf8s	-256(%edx){1to16}, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x74,0x72,0x80]
          vcvtbf162bf8sy	-256(%edx){1to16}, %xmm6 {%k1} {z}

// CHECK: vcvtbf162hf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0xf2]
          vcvtbf162hf8x	%xmm2, %xmm6

// CHECK: vcvtbf162hf8	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x18,0xfb]
          vcvtbf162hf8x	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162hf8	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x18,0xe1]
          vcvtbf162hf8x	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162hf8	(%eax){1to8}, %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x18,0x00]
          vcvtbf162hf8x	(%eax){1to8}, %xmm0

// CHECK: vcvtbf162hf8	1024(%ecx){1to8}, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x18,0xa9,0x00,0x04,0x00,0x00]
          vcvtbf162hf8x	1024(%ecx){1to8}, %xmm5 {%k1}

// CHECK: vcvtbf162hf8	-256(%edx){1to8}, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x18,0x52,0x80]
          vcvtbf162hf8x	-256(%edx){1to8}, %xmm2 {%k1} {z}

// CHECK: vcvtbf162hf8	%ymm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0xde]
          vcvtbf162hf8y	%ymm6, %xmm3

// CHECK: vcvtbf162hf8	%ymm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x18,0xcf]
          vcvtbf162hf8y	%ymm7, %xmm1 {%k1}

// CHECK: vcvtbf162hf8	%ymm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x18,0xc4]
          vcvtbf162hf8y	%ymm4, %xmm0 {%k1} {z}

// CHECK: vcvtbf162hf8	(%eax){1to16}, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x18,0x28]
          vcvtbf162hf8y	(%eax){1to16}, %xmm5

// CHECK: vcvtbf162hf8	1024(%ecx){1to16}, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x18,0x91,0x00,0x04,0x00,0x00]
          vcvtbf162hf8y	1024(%ecx){1to16}, %xmm2 {%k1}

// CHECK: vcvtbf162hf8	-256(%edx){1to16}, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x18,0x72,0x80]
          vcvtbf162hf8y	-256(%edx){1to16}, %xmm6 {%k1} {z}

// CHECK: vcvtbf162hf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0xf2]
          vcvtbf162hf8sx	%xmm2, %xmm6

// CHECK: vcvtbf162hf8s	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x1b,0xfb]
          vcvtbf162hf8sx	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162hf8s	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x1b,0xe1]
          vcvtbf162hf8sx	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%eax){1to8}, %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x1b,0x00]
          vcvtbf162hf8sx	(%eax){1to8}, %xmm0

// CHECK: vcvtbf162hf8s	1024(%ecx){1to8}, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x1b,0xa9,0x00,0x04,0x00,0x00]
          vcvtbf162hf8sx	1024(%ecx){1to8}, %xmm5 {%k1}

// CHECK: vcvtbf162hf8s	-256(%edx){1to8}, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x1b,0x52,0x80]
          vcvtbf162hf8sx	-256(%edx){1to8}, %xmm2 {%k1} {z}

// CHECK: vcvtbf162hf8s	%ymm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0xde]
          vcvtbf162hf8sy	%ymm6, %xmm3

// CHECK: vcvtbf162hf8s	%ymm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x1b,0xcf]
          vcvtbf162hf8sy	%ymm7, %xmm1 {%k1}

// CHECK: vcvtbf162hf8s	%ymm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x1b,0xc4]
          vcvtbf162hf8sy	%ymm4, %xmm0 {%k1} {z}

// CHECK: vcvtbf162hf8s	(%eax){1to16}, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x1b,0x28]
          vcvtbf162hf8sy	(%eax){1to16}, %xmm5

// CHECK: vcvtbf162hf8s	1024(%ecx){1to16}, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x1b,0x91,0x00,0x04,0x00,0x00]
          vcvtbf162hf8sy	1024(%ecx){1to16}, %xmm2 {%k1}

// CHECK: vcvtbf162hf8s	-256(%edx){1to16}, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x1b,0x72,0x80]
          vcvtbf162hf8sy	-256(%edx){1to16}, %xmm6 {%k1} {z}

// CHECK: vcvtbf162uf8	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0xf2]
          vcvtbf162uf8x	%xmm2, %xmm6

// CHECK: vcvtbf162uf8	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x16,0xfb]
          vcvtbf162uf8x	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162uf8	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x16,0xe1]
          vcvtbf162uf8x	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162uf8	(%eax){1to8}, %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x16,0x00]
          vcvtbf162uf8x	(%eax){1to8}, %xmm0

// CHECK: vcvtbf162uf8	1024(%ecx){1to8}, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x16,0xa9,0x00,0x04,0x00,0x00]
          vcvtbf162uf8x	1024(%ecx){1to8}, %xmm5 {%k1}

// CHECK: vcvtbf162uf8	-256(%edx){1to8}, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x16,0x52,0x80]
          vcvtbf162uf8x	-256(%edx){1to8}, %xmm2 {%k1} {z}

// CHECK: vcvtbf162uf8	%ymm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0xde]
          vcvtbf162uf8y	%ymm6, %xmm3

// CHECK: vcvtbf162uf8	%ymm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x16,0xcf]
          vcvtbf162uf8y	%ymm7, %xmm1 {%k1}

// CHECK: vcvtbf162uf8	%ymm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x16,0xc4]
          vcvtbf162uf8y	%ymm4, %xmm0 {%k1} {z}

// CHECK: vcvtbf162uf8	(%eax){1to16}, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x16,0x28]
          vcvtbf162uf8y	(%eax){1to16}, %xmm5

// CHECK: vcvtbf162uf8	1024(%ecx){1to16}, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x16,0x91,0x00,0x04,0x00,0x00]
          vcvtbf162uf8y	1024(%ecx){1to16}, %xmm2 {%k1}

// CHECK: vcvtbf162uf8	-256(%edx){1to16}, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x16,0x72,0x80]
          vcvtbf162uf8y	-256(%edx){1to16}, %xmm6 {%k1} {z}

// CHECK: vcvtbf162uf8s	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0xf2]
          vcvtbf162uf8sx	%xmm2, %xmm6

// CHECK: vcvtbf162uf8s	%xmm3, %xmm7 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x17,0xfb]
          vcvtbf162uf8sx	%xmm3, %xmm7 {%k1}

// CHECK: vcvtbf162uf8s	%xmm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x17,0xe1]
          vcvtbf162uf8sx	%xmm1, %xmm4 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%eax){1to8}, %xmm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x17,0x00]
          vcvtbf162uf8sx	(%eax){1to8}, %xmm0

// CHECK: vcvtbf162uf8s	1024(%ecx){1to8}, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x17,0xa9,0x00,0x04,0x00,0x00]
          vcvtbf162uf8sx	1024(%ecx){1to8}, %xmm5 {%k1}

// CHECK: vcvtbf162uf8s	-256(%edx){1to8}, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x17,0x52,0x80]
          vcvtbf162uf8sx	-256(%edx){1to8}, %xmm2 {%k1} {z}

// CHECK: vcvtbf162uf8s	%ymm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0xde]
          vcvtbf162uf8sy	%ymm6, %xmm3

// CHECK: vcvtbf162uf8s	%ymm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x17,0xcf]
          vcvtbf162uf8sy	%ymm7, %xmm1 {%k1}

// CHECK: vcvtbf162uf8s	%ymm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x17,0xc4]
          vcvtbf162uf8sy	%ymm4, %xmm0 {%k1} {z}

// CHECK: vcvtbf162uf8s	(%eax){1to16}, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x17,0x28]
          vcvtbf162uf8sy	(%eax){1to16}, %xmm5

// CHECK: vcvtbf162uf8s	1024(%ecx){1to16}, %xmm2 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x17,0x91,0x00,0x04,0x00,0x00]
          vcvtbf162uf8sy	1024(%ecx){1to16}, %xmm2 {%k1}

// CHECK: vcvtbf162uf8s	-256(%edx){1to16}, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x17,0x72,0x80]
          vcvtbf162uf8sy	-256(%edx){1to16}, %xmm6 {%k1} {z}

// CHECK: vcvtbf82bf16	%xmm2, %xmm6
// CHECK: encoding: [0x62,0xf5,0xff,0x08,0x1f,0xf2]
          vcvtbf82bf16	%xmm2, %xmm6

// CHECK: vcvtbf82bf16	%xmm3, %xmm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xff,0x09,0x1f,0xf3]
          vcvtbf82bf16	%xmm3, %xmm6 {%k1}

// CHECK: vcvtbf82bf16	%xmm1, %xmm4 {%k2} {z}
// CHECK: encoding: [0x62,0xf5,0xff,0x8a,0x1f,0xe1]
          vcvtbf82bf16	%xmm1, %xmm4 {%k2} {z}

// CHECK: vcvtbf82bf16	268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0xff,0x08,0x1f,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtbf82bf16	291(%edi,%eax,4), %xmm1 {%k3}
// CHECK: encoding: [0x62,0xf5,0xff,0x0b,0x1f,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	291(%edi,%eax,4), %xmm1 {%k3}

// CHECK: vcvtbf82bf16	-512(,%ebp,2), %xmm4 {%k4} {z}
// CHECK: encoding: [0x62,0xf5,0xff,0x8c,0x1f,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	-512(,%ebp,2), %xmm4 {%k4} {z}

// CHECK: vcvtbf82bf16	%xmm3, %ymm0
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1f,0xc3]
          vcvtbf82bf16	%xmm3, %ymm0

// CHECK: vcvtbf82bf16	%xmm6, %ymm3 {%k5}
// CHECK: encoding: [0x62,0xf5,0xff,0x2d,0x1f,0xde]
          vcvtbf82bf16	%xmm6, %ymm3 {%k5}

// CHECK: vcvtbf82bf16	%xmm6, %ymm1 {%k6} {z}
// CHECK: encoding: [0x62,0xf5,0xff,0xae,0x1f,0xce]
          vcvtbf82bf16	%xmm6, %ymm1 {%k6} {z}

// CHECK: vcvtbf82bf16	(%eax), %ymm4
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1f,0x20]
          vcvtbf82bf16	(%eax), %ymm4

// CHECK: vcvtbf82bf16	1024(%ecx), %ymm6 {%k7}
// CHECK: encoding: [0x62,0xf5,0xff,0x2f,0x1f,0x71,0x40]
          vcvtbf82bf16	1024(%ecx), %ymm6 {%k7}

// CHECK: vcvtbf82bf16	-256(%edx), %ymm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xff,0xa9,0x1f,0x4a,0xf0]
          vcvtbf82bf16	-256(%edx), %ymm1 {%k1} {z}

// CHECK: vcvtbf82bf16	%ymm6, %zmm2
// CHECK: encoding: [0x62,0xf5,0xff,0x48,0x1f,0xd6]
          vcvtbf82bf16	%ymm6, %zmm2

// CHECK: vcvtbf82bf16	%ymm0, %zmm6 {%k2}
// CHECK: encoding: [0x62,0xf5,0xff,0x4a,0x1f,0xf0]
          vcvtbf82bf16	%ymm0, %zmm6 {%k2}

// CHECK: vcvtbf82bf16	%ymm3, %zmm6 {%k3} {z}
// CHECK: encoding: [0x62,0xf5,0xff,0xcb,0x1f,0xf3]
          vcvtbf82bf16	%ymm3, %zmm6 {%k3} {z}

// CHECK: vcvtbf82bf16	268435456(%esp,%esi,8), %zmm1
// CHECK: encoding: [0x62,0xf5,0xff,0x48,0x1f,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	268435456(%esp,%esi,8), %zmm1

// CHECK: vcvtbf82bf16	291(%edi,%eax,4), %zmm4 {%k4}
// CHECK: encoding: [0x62,0xf5,0xff,0x4c,0x1f,0xa4,0x87,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	291(%edi,%eax,4), %zmm4 {%k4}

// CHECK: vcvtbf82bf16	-512(,%ebp,2), %zmm6 {%k5} {z}
// CHECK: encoding: [0x62,0xf5,0xff,0xcd,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	-512(,%ebp,2), %zmm6 {%k5} {z}

// CHECK: vcvthf82bf16	%xmm4, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7f,0x08,0x1f,0xf4]
          vcvthf82bf16	%xmm4, %xmm6

// CHECK: vcvthf82bf16	%xmm3, %xmm0 {%k6}
// CHECK: encoding: [0x62,0xf5,0x7f,0x0e,0x1f,0xc3]
          vcvthf82bf16	%xmm3, %xmm0 {%k6}

// CHECK: vcvthf82bf16	%xmm6, %xmm3 {%k7} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0x8f,0x1f,0xde]
          vcvthf82bf16	%xmm6, %xmm3 {%k7} {z}

// CHECK: vcvthf82bf16	(%eax), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7f,0x08,0x1f,0x30]
          vcvthf82bf16	(%eax), %xmm6

// CHECK: vcvthf82bf16	1024(%ecx), %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0x7f,0x09,0x1f,0x89,0x00,0x04,0x00,0x00]
          vcvthf82bf16	1024(%ecx), %xmm1 {%k1}

// CHECK: vcvthf82bf16	-256(%edx), %xmm4 {%k2} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0x8a,0x1f,0x62,0xe0]
          vcvthf82bf16	-256(%edx), %xmm4 {%k2} {z}

// CHECK: vcvthf82bf16	%xmm6, %ymm1
// CHECK: encoding: [0x62,0xf5,0x7f,0x28,0x1f,0xce]
          vcvthf82bf16	%xmm6, %ymm1

// CHECK: vcvthf82bf16	%xmm4, %ymm6 {%k3}
// CHECK: encoding: [0x62,0xf5,0x7f,0x2b,0x1f,0xf4]
          vcvthf82bf16	%xmm4, %ymm6 {%k3}

// CHECK: vcvthf82bf16	%xmm2, %ymm6 {%k4} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0xac,0x1f,0xf2]
          vcvthf82bf16	%xmm2, %ymm6 {%k4} {z}

// CHECK: vcvthf82bf16	268435456(%esp,%esi,8), %ymm0
// CHECK: encoding: [0x62,0xf5,0x7f,0x28,0x1f,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvthf82bf16	268435456(%esp,%esi,8), %ymm0

// CHECK: vcvthf82bf16	291(%edi,%eax,4), %ymm3 {%k5}
// CHECK: encoding: [0x62,0xf5,0x7f,0x2d,0x1f,0x9c,0x87,0x23,0x01,0x00,0x00]
          vcvthf82bf16	291(%edi,%eax,4), %ymm3 {%k5}

// CHECK: vcvthf82bf16	-512(,%ebp,2), %ymm6 {%k6} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0xae,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvthf82bf16	-512(,%ebp,2), %ymm6 {%k6} {z}

// CHECK: vcvthf82bf16	%ymm1, %zmm4
// CHECK: encoding: [0x62,0xf5,0x7f,0x48,0x1f,0xe1]
          vcvthf82bf16	%ymm1, %zmm4

// CHECK: vcvthf82bf16	%ymm6, %zmm1 {%k7}
// CHECK: encoding: [0x62,0xf5,0x7f,0x4f,0x1f,0xce]
          vcvthf82bf16	%ymm6, %zmm1 {%k7}

// CHECK: vcvthf82bf16	%ymm4, %zmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0xc9,0x1f,0xf4]
          vcvthf82bf16	%ymm4, %zmm6 {%k1} {z}

// CHECK: vcvthf82bf16	(%eax), %zmm3
// CHECK: encoding: [0x62,0xf5,0x7f,0x48,0x1f,0x18]
          vcvthf82bf16	(%eax), %zmm3

// CHECK: vcvthf82bf16	1024(%ecx), %zmm6 {%k2}
// CHECK: encoding: [0x62,0xf5,0x7f,0x4a,0x1f,0x71,0x20]
          vcvthf82bf16	1024(%ecx), %zmm6 {%k2}

// CHECK: vcvthf82bf16	-256(%edx), %zmm0 {%k3} {z}
// CHECK: encoding: [0x62,0xf5,0x7f,0xcb,0x1f,0x42,0xf8]
          vcvthf82bf16	-256(%edx), %zmm0 {%k3} {z}

// CHECK: vcvtbiasbf162bf8	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf2,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8	%xmm2, %xmm6, %xmm3

// CHECK: vcvtbiasbf162bf8	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf2,0xf4,0x09,0x74,0xe7]
          vcvtbiasbf162bf8	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvtbiasbf162bf8	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xd4,0x89,0x74,0xd0]
          vcvtbiasbf162bf8	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf2,0xcc,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvtbiasbf162bf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf2,0xc4,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvtbiasbf162bf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xdc,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf2,0xd4,0x18,0x74,0x10]
          vcvtbiasbf162bf8	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvtbiasbf162bf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xcc,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162bf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xc4,0x99,0x74,0x4a,0x80]
          vcvtbiasbf162bf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	%ymm4, %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf2,0xfc,0x28,0x74,0xec]
          vcvtbiasbf162bf8	%ymm4, %ymm0, %xmm5

// CHECK: vcvtbiasbf162bf8	%ymm2, %ymm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf2,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8	%ymm2, %ymm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162bf8	%ymm7, %ymm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xf4,0xa9,0x74,0xe7]
          vcvtbiasbf162bf8	%ymm7, %ymm1, %xmm4 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	268435456(%esp,%esi,8), %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf2,0xfc,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	268435456(%esp,%esi,8), %ymm0, %xmm5

// CHECK: vcvtbiasbf162bf8	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}
// CHECK: encoding: [0x62,0xf2,0xec,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}

// CHECK: vcvtbiasbf162bf8	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xe4,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	(%eax){1to16}, %ymm1, %xmm4
// CHECK: encoding: [0x62,0xf2,0xf4,0x38,0x74,0x20]
          vcvtbiasbf162bf8	(%eax){1to16}, %ymm1, %xmm4

// CHECK: vcvtbiasbf162bf8	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfc,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}

// CHECK: vcvtbiasbf162bf8	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xec,0xb9,0x74,0x72,0x80]
          vcvtbiasbf162bf8	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	%zmm3, %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf2,0xc4,0x48,0x74,0xcb]
          vcvtbiasbf162bf8	%zmm3, %zmm7, %ymm1

// CHECK: vcvtbiasbf162bf8	%zmm4, %zmm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf2,0xfc,0x49,0x74,0xec]
          vcvtbiasbf162bf8	%zmm4, %zmm0, %ymm5 {%k1}

// CHECK: vcvtbiasbf162bf8	%zmm2, %zmm6, %ymm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8	%zmm2, %zmm6, %ymm3 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	268435456(%esp,%esi,8), %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf2,0xc4,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	268435456(%esp,%esi,8), %zmm7, %ymm1

// CHECK: vcvtbiasbf162bf8	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}
// CHECK: encoding: [0x62,0xf2,0xdc,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}

// CHECK: vcvtbiasbf162bf8	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xd4,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}

// CHECK: vcvtbiasbf162bf8	(%eax){1to32}, %zmm6, %ymm3
// CHECK: encoding: [0x62,0xf2,0xcc,0x58,0x74,0x18]
          vcvtbiasbf162bf8	(%eax){1to32}, %zmm6, %ymm3

// CHECK: vcvtbiasbf162bf8	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}
// CHECK: encoding: [0x62,0xf2,0xc4,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}

// CHECK: vcvtbiasbf162bf8	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf2,0xdc,0xd9,0x74,0x42,0x80]
          vcvtbiasbf162bf8	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8s	%xmm2, %xmm6, %xmm3

// CHECK: vcvtbiasbf162bf8s	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf4,0x09,0x74,0xe7]
          vcvtbiasbf162bf8s	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvtbiasbf162bf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd4,0x89,0x74,0xd0]
          vcvtbiasbf162bf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvtbiasbf162bf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc4,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvtbiasbf162bf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdc,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x74,0x10]
          vcvtbiasbf162bf8s	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvtbiasbf162bf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcc,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162bf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc4,0x99,0x74,0x4a,0x80]
          vcvtbiasbf162bf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	%ymm4, %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x74,0xec]
          vcvtbiasbf162bf8s	%ymm4, %ymm0, %xmm5

// CHECK: vcvtbiasbf162bf8s	%ymm2, %ymm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8s	%ymm2, %ymm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162bf8s	%ymm7, %ymm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf4,0xa9,0x74,0xe7]
          vcvtbiasbf162bf8s	%ymm7, %ymm1, %xmm4 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	268435456(%esp,%esi,8), %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	268435456(%esp,%esi,8), %ymm0, %xmm5

// CHECK: vcvtbiasbf162bf8s	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xec,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}

// CHECK: vcvtbiasbf162bf8s	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe4,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	(%eax){1to16}, %ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xf4,0x38,0x74,0x20]
          vcvtbiasbf162bf8s	(%eax){1to16}, %ymm1, %xmm4

// CHECK: vcvtbiasbf162bf8s	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfc,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}

// CHECK: vcvtbiasbf162bf8s	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xec,0xb9,0x74,0x72,0x80]
          vcvtbiasbf162bf8s	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	%zmm3, %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x74,0xcb]
          vcvtbiasbf162bf8s	%zmm3, %zmm7, %ymm1

// CHECK: vcvtbiasbf162bf8s	%zmm4, %zmm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfc,0x49,0x74,0xec]
          vcvtbiasbf162bf8s	%zmm4, %zmm0, %ymm5 {%k1}

// CHECK: vcvtbiasbf162bf8s	%zmm2, %zmm6, %ymm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8s	%zmm2, %zmm6, %ymm3 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	268435456(%esp,%esi,8), %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	268435456(%esp,%esi,8), %zmm7, %ymm1

// CHECK: vcvtbiasbf162bf8s	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdc,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}

// CHECK: vcvtbiasbf162bf8s	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd4,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}

// CHECK: vcvtbiasbf162bf8s	(%eax){1to32}, %zmm6, %ymm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x58,0x74,0x18]
          vcvtbiasbf162bf8s	(%eax){1to32}, %zmm6, %ymm3

// CHECK: vcvtbiasbf162bf8s	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc4,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}

// CHECK: vcvtbiasbf162bf8s	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdc,0xd9,0x74,0x42,0x80]
          vcvtbiasbf162bf8s	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x18,0xda]
          vcvtbiasbf162hf8	%xmm2, %xmm6, %xmm3

// CHECK: vcvtbiasbf162hf8	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf4,0x09,0x18,0xe7]
          vcvtbiasbf162hf8	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvtbiasbf162hf8	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd4,0x89,0x18,0xd0]
          vcvtbiasbf162hf8	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x18,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvtbiasbf162hf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc4,0x09,0x18,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvtbiasbf162hf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdc,0x89,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x18,0x10]
          vcvtbiasbf162hf8	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvtbiasbf162hf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcc,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162hf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc4,0x99,0x18,0x4a,0x80]
          vcvtbiasbf162hf8	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	%ymm4, %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x18,0xec]
          vcvtbiasbf162hf8	%ymm4, %ymm0, %xmm5

// CHECK: vcvtbiasbf162hf8	%ymm2, %ymm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcc,0x29,0x18,0xda]
          vcvtbiasbf162hf8	%ymm2, %ymm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162hf8	%ymm7, %ymm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf4,0xa9,0x18,0xe7]
          vcvtbiasbf162hf8	%ymm7, %ymm1, %xmm4 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	268435456(%esp,%esi,8), %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x18,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	268435456(%esp,%esi,8), %ymm0, %xmm5

// CHECK: vcvtbiasbf162hf8	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xec,0x29,0x18,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}

// CHECK: vcvtbiasbf162hf8	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe4,0xa9,0x18,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	(%eax){1to16}, %ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xf4,0x38,0x18,0x20]
          vcvtbiasbf162hf8	(%eax){1to16}, %ymm1, %xmm4

// CHECK: vcvtbiasbf162hf8	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfc,0x39,0x18,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}

// CHECK: vcvtbiasbf162hf8	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xec,0xb9,0x18,0x72,0x80]
          vcvtbiasbf162hf8	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	%zmm3, %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x18,0xcb]
          vcvtbiasbf162hf8	%zmm3, %zmm7, %ymm1

// CHECK: vcvtbiasbf162hf8	%zmm4, %zmm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfc,0x49,0x18,0xec]
          vcvtbiasbf162hf8	%zmm4, %zmm0, %ymm5 {%k1}

// CHECK: vcvtbiasbf162hf8	%zmm2, %zmm6, %ymm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcc,0xc9,0x18,0xda]
          vcvtbiasbf162hf8	%zmm2, %zmm6, %ymm3 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	268435456(%esp,%esi,8), %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x18,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	268435456(%esp,%esi,8), %zmm7, %ymm1

// CHECK: vcvtbiasbf162hf8	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdc,0x49,0x18,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}

// CHECK: vcvtbiasbf162hf8	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd4,0xc9,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}

// CHECK: vcvtbiasbf162hf8	(%eax){1to32}, %zmm6, %ymm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x58,0x18,0x18]
          vcvtbiasbf162hf8	(%eax){1to32}, %zmm6, %ymm3

// CHECK: vcvtbiasbf162hf8	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc4,0x59,0x18,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}

// CHECK: vcvtbiasbf162hf8	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdc,0xd9,0x18,0x42,0x80]
          vcvtbiasbf162hf8	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	%xmm2, %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x1b,0xda]
          vcvtbiasbf162hf8s	%xmm2, %xmm6, %xmm3

// CHECK: vcvtbiasbf162hf8s	%xmm7, %xmm1, %xmm4 {%k1}
// CHECK: encoding: [0x62,0xf5,0xf4,0x09,0x1b,0xe7]
          vcvtbiasbf162hf8s	%xmm7, %xmm1, %xmm4 {%k1}

// CHECK: vcvtbiasbf162hf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd4,0x89,0x1b,0xd0]
          vcvtbiasbf162hf8s	%xmm0, %xmm5, %xmm2 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	268435456(%esp,%esi,8), %xmm6, %xmm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x1b,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	268435456(%esp,%esi,8), %xmm6, %xmm3

// CHECK: vcvtbiasbf162hf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc4,0x09,0x1b,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	291(%edi,%eax,4), %xmm7, %xmm1 {%k1}

// CHECK: vcvtbiasbf162hf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdc,0x89,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	-512(,%ebp,2), %xmm4, %xmm0 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	(%eax){1to8}, %xmm5, %xmm2
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x1b,0x10]
          vcvtbiasbf162hf8s	(%eax){1to8}, %xmm5, %xmm2

// CHECK: vcvtbiasbf162hf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcc,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	1024(%ecx){1to8}, %xmm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162hf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xc4,0x99,0x1b,0x4a,0x80]
          vcvtbiasbf162hf8s	-256(%edx){1to8}, %xmm7, %xmm1 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	%ymm4, %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x1b,0xec]
          vcvtbiasbf162hf8s	%ymm4, %ymm0, %xmm5

// CHECK: vcvtbiasbf162hf8s	%ymm2, %ymm6, %xmm3 {%k1}
// CHECK: encoding: [0x62,0xf5,0xcc,0x29,0x1b,0xda]
          vcvtbiasbf162hf8s	%ymm2, %ymm6, %xmm3 {%k1}

// CHECK: vcvtbiasbf162hf8s	%ymm7, %ymm1, %xmm4 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xf4,0xa9,0x1b,0xe7]
          vcvtbiasbf162hf8s	%ymm7, %ymm1, %xmm4 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	268435456(%esp,%esi,8), %ymm0, %xmm5
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x1b,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	268435456(%esp,%esi,8), %ymm0, %xmm5

// CHECK: vcvtbiasbf162hf8s	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}
// CHECK: encoding: [0x62,0xf5,0xec,0x29,0x1b,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	291(%edi,%eax,4), %ymm2, %xmm6 {%k1}

// CHECK: vcvtbiasbf162hf8s	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xe4,0xa9,0x1b,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	-512(,%ebp,2), %ymm3, %xmm7 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	(%eax){1to16}, %ymm1, %xmm4
// CHECK: encoding: [0x62,0xf5,0xf4,0x38,0x1b,0x20]
          vcvtbiasbf162hf8s	(%eax){1to16}, %ymm1, %xmm4

// CHECK: vcvtbiasbf162hf8s	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfc,0x39,0x1b,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	1024(%ecx){1to16}, %ymm0, %xmm5 {%k1}

// CHECK: vcvtbiasbf162hf8s	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xec,0xb9,0x1b,0x72,0x80]
          vcvtbiasbf162hf8s	-256(%edx){1to16}, %ymm2, %xmm6 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	%zmm3, %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x1b,0xcb]
          vcvtbiasbf162hf8s	%zmm3, %zmm7, %ymm1

// CHECK: vcvtbiasbf162hf8s	%zmm4, %zmm0, %ymm5 {%k1}
// CHECK: encoding: [0x62,0xf5,0xfc,0x49,0x1b,0xec]
          vcvtbiasbf162hf8s	%zmm4, %zmm0, %ymm5 {%k1}

// CHECK: vcvtbiasbf162hf8s	%zmm2, %zmm6, %ymm3 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xcc,0xc9,0x1b,0xda]
          vcvtbiasbf162hf8s	%zmm2, %zmm6, %ymm3 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	268435456(%esp,%esi,8), %zmm7, %ymm1
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x1b,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	268435456(%esp,%esi,8), %zmm7, %ymm1

// CHECK: vcvtbiasbf162hf8s	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}
// CHECK: encoding: [0x62,0xf5,0xdc,0x49,0x1b,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	291(%edi,%eax,4), %zmm4, %ymm0 {%k1}

// CHECK: vcvtbiasbf162hf8s	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xd4,0xc9,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	-512(,%ebp,2), %zmm5, %ymm2 {%k1} {z}

// CHECK: vcvtbiasbf162hf8s	(%eax){1to32}, %zmm6, %ymm3
// CHECK: encoding: [0x62,0xf5,0xcc,0x58,0x1b,0x18]
          vcvtbiasbf162hf8s	(%eax){1to32}, %zmm6, %ymm3

// CHECK: vcvtbiasbf162hf8s	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}
// CHECK: encoding: [0x62,0xf5,0xc4,0x59,0x1b,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	1024(%ecx){1to32}, %zmm7, %ymm1 {%k1}

// CHECK: vcvtbiasbf162hf8s	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}
// CHECK: encoding: [0x62,0xf5,0xdc,0xd9,0x1b,0x42,0x80]
          vcvtbiasbf162hf8s	-256(%edx){1to32}, %zmm4, %ymm0 {%k1} {z}
