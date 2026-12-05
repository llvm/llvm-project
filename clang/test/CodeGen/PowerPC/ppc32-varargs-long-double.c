// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +spe -emit-llvm -o - %s | FileCheck %s --check-prefix=SPE

// An IBM double-double long double takes two consecutive FPRs, starting at
// any register, so it goes to the overflow area once seven FPRs are used. In
// the overflow area its slot is aligned to 8, not to its 16-byte alignment.

#include <stdarg.h>

// CHECK-LABEL: define{{.*}} ppc_fp128 @get(
// CHECK:         %fpr = getelementptr inbounds nuw %struct.__va_list_tag, ptr %{{.*}}, i32 0, i32 1
// CHECK:         %numUsedRegs = load i8, ptr %fpr
// CHECK-NEXT:    %cond = icmp ult i8 %numUsedRegs, 7
// CHECK:       using_regs:
// CHECK:         mul i8 %numUsedRegs, 8
// CHECK:         add i8 %numUsedRegs, 2
// CHECK:       using_overflow:
// CHECK-NEXT:    store i8 8, ptr %fpr
// CHECK:         getelementptr inbounds i8, ptr %argp.cur, i32 7
// CHECK-NEXT:    %argp.cur.aligned = call ptr @llvm.ptrmask.p0.i32(ptr %{{.*}}, i32 -8)
// CHECK-NEXT:    getelementptr inbounds i8, ptr %argp.cur.aligned, i32 16

// SPE-LABEL: define{{.*}} @get(
// SPE:         %gpr = getelementptr inbounds nuw %struct.__va_list_tag, ptr %{{.*}}, i32 0, i32 0
// SPE-NOT:     %fpr
// SPE:         icmp ult i8 %{{.*}}, 8
long double get(va_list ap) { return va_arg(ap, long double); }

// A double still takes one FPR.
// CHECK-LABEL: define{{.*}} double @getd(
// CHECK:         %cond = icmp ult i8 %numUsedRegs, 8
// CHECK:         add i8 %numUsedRegs, 1
double getd(va_list ap) { return va_arg(ap, double); }
