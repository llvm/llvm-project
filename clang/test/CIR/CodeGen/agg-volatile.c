// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR %s < %t.cir
// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM %s < %t-cir.ll
// RUN: %clang_cc1 -std=c23 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM %s < %t.ll

volatile struct S {
  int i;
} a;

void agg_volatile_lvalue_to_rvalue(void) {
  (void)a;
}

// CIR: %[[AGG_TMP_ADDR:.*]] = cir.alloca "agg.tmp.ensured" {{.*}} : !cir.ptr<!rec_S>
// CIR: %[[A:.*]] = cir.get_global @a : !cir.ptr<!rec_S>
// CIR: cir.copy %[[A]] {{.*}} to %[[AGG_TMP_ADDR]] {{.*}} volatile : !cir.ptr<!rec_S>

// LLVM: %[[AGG_TMP_ADDR:.*]] = alloca %struct.S, align 4
// LLVM: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %[[AGG_TMP_ADDR]], ptr align 4 @a, i64 4, i1 true)
