// REQUIRES: powerpc-registered-target
// RUN: %clang_cc1 -triple powerpc-unknown-openbsd -fblocks -emit-llvm -o - %s | FileCheck %s

#include <stdarg.h>

id testObject(va_list ap) {
  return va_arg(ap, id);
}
// CHECK: @testObject
// CHECK: using_regs:
// CHECK-NEXT: getelementptr inbounds nuw i8, ptr %{{[0-9]+}}, i32 8
// CHECK-NEXT: load ptr, ptr %{{[0-9]+}}, align 4
// CHECK-NEXT: [[OFF:%[0-9]+]] = mul i8 %numUsedRegs, 4
// CHECK-NEXT: [[OFFEXT:%[0-9]+]] = sext i8 [[OFF]] to i32
// CHECK-NEXT: getelementptr inbounds i8, ptr %{{[0-9]+}}, i32 [[OFFEXT]]
// CHECK-NEXT: add i8 %numUsedRegs, 1
// CHECK-NEXT: store i8 %{{[0-9]+}}, ptr %gpr, align 4
// CHECK-NEXT: br label %cont

typedef void (^block)(void);
block testBlock(va_list ap) {
  return va_arg(ap, block);
}
// CHECK: @testBlock
// CHECK: using_regs:
// CHECK-NEXT: getelementptr inbounds nuw i8, ptr %{{[0-9]+}}, i32 8
// CHECK-NEXT: load ptr, ptr %{{[0-9]+}}, align 4
// CHECK-NEXT: [[OFF:%[0-9]+]] = mul i8 %numUsedRegs, 4
// CHECK-NEXT: [[OFFEXT:%[0-9]+]] = sext i8 [[OFF]] to i32
// CHECK-NEXT: getelementptr inbounds i8, ptr %{{[0-9]+}}, i32 [[OFFEXT]]
// CHECK-NEXT: add i8 %numUsedRegs, 1
// CHECK-NEXT: store i8 %{{[0-9]+}}, ptr %gpr, align 4
// CHECK-NEXT: br label %cont
