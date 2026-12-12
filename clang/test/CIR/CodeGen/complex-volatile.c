// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=CHECK,OGCG

_Alignas(32) volatile _Complex int device;

// CHECK-LABEL: define {{.*}}@real_part(
// CHECK-NOT: load volatile
// CHECK: load volatile i32, ptr @device, align 32
// CHECK-NOT: load volatile
// CHECK: ret i32
int real_part(void) { return __real__ device; }

// CHECK-LABEL: define {{.*}}@imag_part(
// CHECK-NOT: load volatile
// CHECK: load volatile i32, ptr getelementptr inbounds nuw (i8, ptr @device, i64 4), align 4
// CHECK-NOT: load volatile
// CHECK: ret i32
int imag_part(void) { return __imag__ device; }

// CHECK-LABEL: define {{.*}}@set_imag(
// CHECK: store volatile i32 {{.*}}, ptr getelementptr inbounds nuw (i8, ptr @device, i64 4), align 4
void set_imag(int n) { __imag__ device = n; }

// CHECK-LABEL: define {{.*}}@half_imag(
// CIR-NOT: load volatile
// OGCG: load volatile half, {{.*}}, align 2
// CHECK: %[[IMAG:.*]] = load volatile half, {{.*}}, align 2
// CHECK-NOT: load volatile
// CHECK: fpext half %[[IMAG]] to float
// CHECK: fptrunc float
// CHECK: ret half
_Float16 half_imag(volatile _Complex _Float16 *p) { return __imag__ *p; }
