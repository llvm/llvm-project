// RUN: llvm-mc -triple x86_64-unknown-unknown -mattr=+acev2 -show-encoding %s | FileCheck %s

// CHECK: top4mxbsups $15, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x36,0x48,0x8f,0xe0,0x0f]
          top4mxbsups $15, %zmm9, %zmm8, %tmm4

// CHECK: top4mxbsups $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x06,0x40,0x8f,0xfe,0xff]
          top4mxbsups $255, %zmm31, %zmm30, %tmm7

// CHECK: top4mxbsups $0, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6e,0x48,0x8f,0xc1,0x00]
          top4mxbsups $0, %zmm2, %zmm1, %tmm0

// CHECK: top4mxbusps $15, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x35,0x48,0x8f,0xe0,0x0f]
          top4mxbusps $15, %zmm9, %zmm8, %tmm4

// CHECK: top4mxbusps $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x05,0x40,0x8f,0xfe,0xff]
          top4mxbusps $255, %zmm31, %zmm30, %tmm7

// CHECK: top4mxbusps $0, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6d,0x48,0x8f,0xc1,0x00]
          top4mxbusps $0, %zmm2, %zmm1, %tmm0

// CHECK: top4mxbuups $15, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x34,0x48,0x8f,0xe0,0x0f]
          top4mxbuups $15, %zmm9, %zmm8, %tmm4

// CHECK: top4mxbuups $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x04,0x40,0x8f,0xfe,0xff]
          top4mxbuups $255, %zmm31, %zmm30, %tmm7

// CHECK: top4mxbuups $0, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6c,0x48,0x8f,0xc1,0x00]
          top4mxbuups $0, %zmm2, %zmm1, %tmm0

// CHECK: top8fmxbf4ps $91, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x36,0x48,0x8c,0xe0,0x5b]
          top8fmxbf4ps $91, %zmm9, %zmm8, %tmm4

// CHECK: top8fmxbf4ps $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x06,0x40,0x8c,0xfe,0xff]
          top8fmxbf4ps $255, %zmm31, %zmm30, %tmm7

// CHECK: top8fmxbf4ps $64, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6e,0x48,0x8c,0xc1,0x40]
          top8fmxbf4ps $64, %zmm2, %zmm1, %tmm0

// CHECK: top8fmxnssps $91, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x37,0x48,0x8e,0xe0,0x5b]
          top8fmxnssps $91, %zmm9, %zmm8, %tmm4

// CHECK: top8fmxnssps $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x07,0x40,0x8e,0xfe,0xff]
          top8fmxnssps $255, %zmm31, %zmm30, %tmm7

// CHECK: top8fmxnssps $64, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6f,0x48,0x8e,0xc1,0x40]
          top8fmxnssps $64, %zmm2, %zmm1, %tmm0

// CHECK: top8fmxnsups $91, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x36,0x48,0x8e,0xe0,0x5b]
          top8fmxnsups $91, %zmm9, %zmm8, %tmm4

// CHECK: top8fmxnsups $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x06,0x40,0x8e,0xfe,0xff]
          top8fmxnsups $255, %zmm31, %zmm30, %tmm7

// CHECK: top8fmxnsups $64, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6e,0x48,0x8e,0xc1,0x40]
          top8fmxnsups $64, %zmm2, %zmm1, %tmm0

// CHECK: top8fmxnusps $91, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x35,0x48,0x8e,0xe0,0x5b]
          top8fmxnusps $91, %zmm9, %zmm8, %tmm4

// CHECK: top8fmxnusps $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x05,0x40,0x8e,0xfe,0xff]
          top8fmxnusps $255, %zmm31, %zmm30, %tmm7

// CHECK: top8fmxnusps $64, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6d,0x48,0x8e,0xc1,0x40]
          top8fmxnusps $64, %zmm2, %zmm1, %tmm0

// CHECK: top8fmxnuups $91, %zmm9, %zmm8, %tmm4
// CHECK: encoding: [0x62,0xd3,0x34,0x48,0x8e,0xe0,0x5b]
          top8fmxnuups $91, %zmm9, %zmm8, %tmm4

// CHECK: top8fmxnuups $255, %zmm31, %zmm30, %tmm7
// CHECK: encoding: [0x62,0x93,0x04,0x40,0x8e,0xfe,0xff]
          top8fmxnuups $255, %zmm31, %zmm30, %tmm7

// CHECK: top8fmxnuups $64, %zmm2, %zmm1, %tmm0
// CHECK: encoding: [0x62,0xf3,0x6c,0x48,0x8e,0xc1,0x40]
          top8fmxnuups $64, %zmm2, %zmm1, %tmm0
