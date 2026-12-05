// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +altivec -emit-llvm -o - %s | FileCheck %s

// An AltiVec vector argument to a variadic function goes in the overflow
// area, aligned to 16, and does not use up a GPR; an int after it is still
// passed in a GPR. va_arg must not touch the GPR count.

typedef __builtin_va_list va_list;

// CHECK-LABEL: define{{.*}} <4 x i32> @v(
// CHECK-NOT:     %gpr
// CHECK-NOT:     numUsedRegs
// CHECK:         %[[P:.+]] = getelementptr inbounds nuw %struct.__va_list_tag, ptr %{{.+}}, i32 0, i32 3
// CHECK-NEXT:    %argp.cur = load ptr, ptr %[[P]], align 4
// CHECK-NEXT:    %[[R:.+]] = getelementptr inbounds i8, ptr %argp.cur, i32 15
// CHECK-NEXT:    %argp.cur.aligned = call ptr @llvm.ptrmask.p0.i32(ptr %[[R]], i32 -16)
// CHECK-NEXT:    %argp.next = getelementptr inbounds i8, ptr %argp.cur.aligned, i32 16
// CHECK-NEXT:    store ptr %argp.next, ptr %[[P]], align 4
// CHECK-NEXT:    load <4 x i32>, ptr %argp.cur.aligned, align 16
vector int v(va_list ap) { return __builtin_va_arg(ap, vector int); }
