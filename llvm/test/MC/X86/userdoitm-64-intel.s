// RUN: llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: rddoitm eax
// CHECK: encoding: [0xf3,0x0f,0x1e,0xf0]
          rddoitm eax

// CHECK: rddoitm ecx
// CHECK: encoding: [0xf3,0x0f,0x1e,0xf1]
          rddoitm ecx

// CHECK: rddoitm r9d
// CHECK: encoding: [0xf3,0x41,0x0f,0x1e,0xf1]
          rddoitm r9d

// CHECK: rddoitm rax
// CHECK: encoding: [0xf3,0x48,0x0f,0x1e,0xf0]
          rddoitm rax

// CHECK: rddoitm r9
// CHECK: encoding: [0xf3,0x49,0x0f,0x1e,0xf1]
          rddoitm r9

// CHECK: rddoitm r16d
// CHECK: encoding: [0xf3,0xd5,0x90,0x1e,0xf0]
          rddoitm r16d

// CHECK: rddoitm r17
// CHECK: encoding: [0xf3,0xd5,0x98,0x1e,0xf1]
          rddoitm r17

// CHECK: wrdoitm eax
// CHECK: encoding: [0xf2,0x0f,0x1e,0xf0]
          wrdoitm eax

// CHECK: wrdoitm ecx
// CHECK: encoding: [0xf2,0x0f,0x1e,0xf1]
          wrdoitm ecx

// CHECK: wrdoitm r9d
// CHECK: encoding: [0xf2,0x41,0x0f,0x1e,0xf1]
          wrdoitm r9d

// CHECK: wrdoitm rax
// CHECK: encoding: [0xf2,0x48,0x0f,0x1e,0xf0]
          wrdoitm rax

// CHECK: wrdoitm r9
// CHECK: encoding: [0xf2,0x49,0x0f,0x1e,0xf1]
          wrdoitm r9

// CHECK: wrdoitm r16d
// CHECK: encoding: [0xf2,0xd5,0x90,0x1e,0xf0]
          wrdoitm r16d

// CHECK: wrdoitm r17
// CHECK: encoding: [0xf2,0xd5,0x98,0x1e,0xf1]
          wrdoitm r17

// CHECK: setdoitm
// CHECK: encoding: [0xf3,0x0f,0x1e,0xfc]
          setdoitm
