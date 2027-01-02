// RUN: llvm-mc -triple i386 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: rddoitm eax
// CHECK: encoding: [0xf3,0x0f,0x1e,0xf0]
          rddoitm eax

// CHECK: rddoitm ecx
// CHECK: encoding: [0xf3,0x0f,0x1e,0xf1]
          rddoitm ecx

// CHECK: wrdoitm eax
// CHECK: encoding: [0xf2,0x0f,0x1e,0xf0]
          wrdoitm eax

// CHECK: wrdoitm ecx
// CHECK: encoding: [0xf2,0x0f,0x1e,0xf1]
          wrdoitm ecx

// CHECK: setdoitm
// CHECK: encoding: [0xf3,0x0f,0x1e,0xfc]
          setdoitm
