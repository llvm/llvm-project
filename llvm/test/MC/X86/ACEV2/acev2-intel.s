// RUN: llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=1 -mattr=+acev2 --show-encoding %s | FileCheck %s

// CHECK: top4mxbsups tmm4, zmm8, zmm9, 15
// CHECK: encoding: [0x62,0xd3,0x36,0x48,0x8f,0xe0,0x0f]
          top4mxbsups tmm4, zmm8, zmm9, 15

// CHECK: top4mxbsups tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x06,0x40,0x8f,0xfe,0xff]
          top4mxbsups tmm7, zmm30, zmm31, 255

// CHECK: top4mxbsups tmm0, zmm1, zmm2, 0
// CHECK: encoding: [0x62,0xf3,0x6e,0x48,0x8f,0xc1,0x00]
          top4mxbsups tmm0, zmm1, zmm2, 0

// CHECK: top4mxbusps tmm4, zmm8, zmm9, 15
// CHECK: encoding: [0x62,0xd3,0x35,0x48,0x8f,0xe0,0x0f]
          top4mxbusps tmm4, zmm8, zmm9, 15

// CHECK: top4mxbusps tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x05,0x40,0x8f,0xfe,0xff]
          top4mxbusps tmm7, zmm30, zmm31, 255

// CHECK: top4mxbusps tmm0, zmm1, zmm2, 0
// CHECK: encoding: [0x62,0xf3,0x6d,0x48,0x8f,0xc1,0x00]
          top4mxbusps tmm0, zmm1, zmm2, 0

// CHECK: top4mxbuups tmm4, zmm8, zmm9, 15
// CHECK: encoding: [0x62,0xd3,0x34,0x48,0x8f,0xe0,0x0f]
          top4mxbuups tmm4, zmm8, zmm9, 15

// CHECK: top4mxbuups tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x04,0x40,0x8f,0xfe,0xff]
          top4mxbuups tmm7, zmm30, zmm31, 255

// CHECK: top4mxbuups tmm0, zmm1, zmm2, 0
// CHECK: encoding: [0x62,0xf3,0x6c,0x48,0x8f,0xc1,0x00]
          top4mxbuups tmm0, zmm1, zmm2, 0

// CHECK: top8fmxbf4ps tmm4, zmm8, zmm9, 91
// CHECK: encoding: [0x62,0xd3,0x36,0x48,0x8c,0xe0,0x5b]
          top8fmxbf4ps tmm4, zmm8, zmm9, 91

// CHECK: top8fmxbf4ps tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x06,0x40,0x8c,0xfe,0xff]
          top8fmxbf4ps tmm7, zmm30, zmm31, 255

// CHECK: top8fmxbf4ps tmm0, zmm1, zmm2, 64
// CHECK: encoding: [0x62,0xf3,0x6e,0x48,0x8c,0xc1,0x40]
          top8fmxbf4ps tmm0, zmm1, zmm2, 64

// CHECK: top8fmxnssps tmm4, zmm8, zmm9, 91
// CHECK: encoding: [0x62,0xd3,0x37,0x48,0x8e,0xe0,0x5b]
          top8fmxnssps tmm4, zmm8, zmm9, 91

// CHECK: top8fmxnssps tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x07,0x40,0x8e,0xfe,0xff]
          top8fmxnssps tmm7, zmm30, zmm31, 255

// CHECK: top8fmxnssps tmm0, zmm1, zmm2, 64
// CHECK: encoding: [0x62,0xf3,0x6f,0x48,0x8e,0xc1,0x40]
          top8fmxnssps tmm0, zmm1, zmm2, 64

// CHECK: top8fmxnsups tmm4, zmm8, zmm9, 91
// CHECK: encoding: [0x62,0xd3,0x36,0x48,0x8e,0xe0,0x5b]
          top8fmxnsups tmm4, zmm8, zmm9, 91

// CHECK: top8fmxnsups tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x06,0x40,0x8e,0xfe,0xff]
          top8fmxnsups tmm7, zmm30, zmm31, 255

// CHECK: top8fmxnsups tmm0, zmm1, zmm2, 64
// CHECK: encoding: [0x62,0xf3,0x6e,0x48,0x8e,0xc1,0x40]
          top8fmxnsups tmm0, zmm1, zmm2, 64

// CHECK: top8fmxnusps tmm4, zmm8, zmm9, 91
// CHECK: encoding: [0x62,0xd3,0x35,0x48,0x8e,0xe0,0x5b]
          top8fmxnusps tmm4, zmm8, zmm9, 91

// CHECK: top8fmxnusps tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x05,0x40,0x8e,0xfe,0xff]
          top8fmxnusps tmm7, zmm30, zmm31, 255

// CHECK: top8fmxnusps tmm0, zmm1, zmm2, 64
// CHECK: encoding: [0x62,0xf3,0x6d,0x48,0x8e,0xc1,0x40]
          top8fmxnusps tmm0, zmm1, zmm2, 64

// CHECK: top8fmxnuups tmm4, zmm8, zmm9, 91
// CHECK: encoding: [0x62,0xd3,0x34,0x48,0x8e,0xe0,0x5b]
          top8fmxnuups tmm4, zmm8, zmm9, 91

// CHECK: top8fmxnuups tmm7, zmm30, zmm31, 255
// CHECK: encoding: [0x62,0x93,0x04,0x40,0x8e,0xfe,0xff]
          top8fmxnuups tmm7, zmm30, zmm31, 255

// CHECK: top8fmxnuups tmm0, zmm1, zmm2, 64
// CHECK: encoding: [0x62,0xf3,0x6c,0x48,0x8e,0xc1,0x40]
          top8fmxnuups tmm0, zmm1, zmm2, 64
