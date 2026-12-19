// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +altivec -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,ALTIVEC
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,NOALTIVEC

// An AltiVec vector argument to a variadic function goes in the overflow
// area, aligned to 16, and does not use up a GPR; an int after it is still
// passed in a GPR. va_arg must not touch the GPR count.

typedef __builtin_va_list va_list;
typedef int v4si __attribute__((vector_size(16)));
typedef double v2df __attribute__((vector_size(16)));

// CHECK-LABEL: define{{.*}} <4 x i32> @v(
// ALTIVEC-NOT:     %gpr
// ALTIVEC-NOT:     numUsedRegs
// ALTIVEC:         %[[P:.+]] = getelementptr inbounds nuw i8, ptr %{{.+}}, i32 4
// ALTIVEC-NEXT:    %argp.cur = load ptr, ptr %[[P]], align 4
// ALTIVEC-NEXT:    %[[R:.+]] = getelementptr inbounds i8, ptr %argp.cur, i32 15
// ALTIVEC-NEXT:    %argp.cur.aligned = call ptr @llvm.ptrmask.p0.i32(ptr %[[R]], i32 -16)
// ALTIVEC-NEXT:    %argp.next = getelementptr inbounds i8, ptr %argp.cur.aligned, i32 16
// ALTIVEC-NEXT:    store ptr %argp.next, ptr %[[P]], align 4
// ALTIVEC-NEXT:    load <4 x i32>, ptr %argp.cur.aligned, align 16
// NOALTIVEC:       %numUsedRegs = load i8, ptr %gpr
v4si v(va_list ap) { return __builtin_va_arg(ap, v4si); }

// A vector of 64-bit elements is not an AltiVec type.
// CHECK-LABEL: define{{.*}} <2 x double> @d(
// CHECK:         %numUsedRegs = load i8, ptr %gpr
v2df d(va_list ap) { return __builtin_va_arg(ap, v2df); }
