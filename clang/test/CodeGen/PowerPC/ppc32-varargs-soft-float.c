// REQUIRES: powerpc-registered-target
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -msoft-float -mfloat-abi soft -emit-llvm -o - %s | FileCheck %s

#include <stdarg.h>

// With soft float, an IBM long double takes four consecutive GPRs or none,
// starting at any GPR, and a word-aligned overflow slot.
// CHECK-LABEL: define{{.*}} ppc_fp128 @get_long_double(
// CHECK:         %numUsedRegs = load i8, ptr %gpr
// CHECK-NEXT:    %cond = icmp ult i8 %numUsedRegs, 5
// CHECK:       using_regs:
// CHECK:         mul i8 %numUsedRegs, 4
// CHECK:         add i8 %numUsedRegs, 4
// CHECK:       using_overflow:
// CHECK-NEXT:    store i8 8, ptr %gpr
// CHECK-NOT:     ptrmask
// CHECK:         getelementptr inbounds i8, ptr %argp.cur, i32 16
long double get_long_double(va_list ap) { return va_arg(ap, long double); }

// A double takes an aligned GPR pair and a doubleword-aligned overflow slot.
// CHECK-LABEL: define{{.*}} double @get_double(
// CHECK:         and i8 %{{.*}}, -2
// CHECK:         icmp ult i8 %{{.*}}, 8
// CHECK:         add i8 %{{.*}}, 2
// CHECK:         call ptr @llvm.ptrmask.p0.i32(ptr %{{.*}}, i32 -8)
double get_double(va_list ap) { return va_arg(ap, double); }
