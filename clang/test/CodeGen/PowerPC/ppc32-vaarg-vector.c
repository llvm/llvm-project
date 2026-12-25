// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +altivec -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,ALTIVEC,VR
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,NOALTIVEC
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +altivec -target-feature +vsx -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,VSX,VR

// An AltiVec vector argument to a variadic function goes in the overflow
// area, aligned to 16, and does not use up a GPR; an int after it is still
// passed in a GPR. va_arg must not touch the GPR count.

typedef __builtin_va_list va_list;
typedef int v4si __attribute__((vector_size(16)));
typedef double v2df __attribute__((vector_size(16)));

// CHECK-LABEL: define{{.*}} <4 x i32> @v(
// VR-NOT:     %gpr
// VR-NOT:     numUsedRegs
// VR:         %[[P:.+]] = getelementptr inbounds nuw i8, ptr %{{.+}}, i32 4
// VR-NEXT:    %argp.cur = load ptr, ptr %[[P]], align 4
// VR-NEXT:    %[[R:.+]] = getelementptr inbounds i8, ptr %argp.cur, i32 15
// VR-NEXT:    %argp.cur.aligned = call ptr @llvm.ptrmask.p0.i32(ptr %[[R]], i32 -16)
// VR-NEXT:    %argp.next = getelementptr inbounds i8, ptr %argp.cur.aligned, i32 16
// VR-NEXT:    store ptr %argp.next, ptr %[[P]], align 4
// VR-NEXT:    load <4 x i32>, ptr %argp.cur.aligned, align 16
// NOALTIVEC:       %numUsedRegs = load i8, ptr %gpr
v4si v(va_list ap) { return __builtin_va_arg(ap, v4si); }

// A vector of 64-bit elements is a legal vector type only with VSX.
// CHECK-LABEL: define{{.*}} <2 x double> @d(
// ALTIVEC:       %numUsedRegs = load i8, ptr %gpr
// NOALTIVEC:     %numUsedRegs = load i8, ptr %gpr
// VSX-NOT:       numUsedRegs
// VSX:           %argp.cur.aligned = call ptr @llvm.ptrmask.p0.i32(ptr %{{.+}}, i32 -16)
// VSX:           load <2 x double>, ptr %argp.cur.aligned, align 16
v2df d(va_list ap) { return __builtin_va_arg(ap, v2df); }
