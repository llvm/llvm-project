// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir \
// RUN:   -emit-cir %s -o %t.cir
// RUN: FileCheck %s --check-prefix=CIR --input-file=%t.cir
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir \
// RUN:   -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM,CIRLLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM,OGCG

_Alignas(32) volatile _Complex int device;

// CIR-LABEL: cir.func {{.*}}@real_part(
// CIR-NOT: cir.load volatile
// CIR: %[[GLOBAL:[^ ]+]] = cir.get_global @device
// CIR-NEXT: %[[REAL:[^ ]+]] = cir.complex.real_ptr %[[GLOBAL]]
// CIR-NEXT: cir.load volatile align(32) %[[REAL]]
// CIR-NOT: cir.load volatile
// CIR: cir.return
// LLVM-LABEL: define {{.*}}@real_part(
// LLVM-NOT: load volatile
// LLVM: load volatile i32, ptr @device, align 32
// LLVM-NOT: load volatile
// LLVM: ret i32
int real_part(void) { return __real__ device; }

// CIR-LABEL: cir.func {{.*}}@imag_part(
// CIR-NOT: cir.load volatile
// CIR: %[[GLOBAL:[^ ]+]] = cir.get_global @device
// CIR-NEXT: %[[IMAG:[^ ]+]] = cir.complex.imag_ptr %[[GLOBAL]]
// CIR-NEXT: cir.load volatile align(4) %[[IMAG]]
// CIR-NOT: cir.load volatile
// CIR: cir.return
// LLVM-LABEL: define {{.*}}@imag_part(
// LLVM-NOT: load volatile
// LLVM: load volatile i32, ptr getelementptr inbounds nuw
// LLVM-SAME: (i8, ptr @device, i64 4), align 4
// LLVM-NOT: load volatile
// LLVM: ret i32
int imag_part(void) { return __imag__ device; }

// CIR-LABEL: cir.func {{.*}}@set_imag(
// CIR: %[[GLOBAL:[^ ]+]] = cir.get_global @device
// CIR-NEXT: %[[IMAG:[^ ]+]] = cir.complex.imag_ptr %[[GLOBAL]]
// CIR-NEXT: cir.store volatile align(4) %{{[^,]+}}, %[[IMAG]]
// LLVM-LABEL: define {{.*}}@set_imag(
// LLVM: store volatile i32 {{.*}}, ptr getelementptr inbounds nuw
// LLVM-SAME: (i8, ptr @device, i64 4), align 4
void set_imag(int n) { __imag__ device = n; }

// CIR-LABEL: cir.func {{.*}}@half_imag(
// CIR-NOT: cir.load volatile
// CIR: %[[IMAG:[^ ]+]] = cir.complex.imag_ptr
// CIR-NEXT: %[[HALF:[^ ]+]] = cir.load volatile align(2) %[[IMAG]]
// CIR-NEXT: cir.cast floating %[[HALF]] : !cir.f16 -> !cir.float
// CIR-NOT: cir.load volatile
// CIR: cir.return
// LLVM-LABEL: define {{.*}}@half_imag(
// CIRLLVM-NOT: load volatile
// OGCG: load volatile half, {{.*}}, align 2
// LLVM: %[[IMAG:.*]] = load volatile half, {{.*}}, align 2
// LLVM-NOT: load volatile
// LLVM: fpext half %[[IMAG]] to float
// LLVM: fptrunc float
// LLVM: ret half
_Float16 half_imag(volatile _Complex _Float16 *p) { return __imag__ * p; }
