// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-volatile -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-volatile -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-volatile -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

struct foo {
  volatile int x;
};

struct wide {
  volatile int x[4];
};

void volatile_int(volatile int *p, volatile int *q) { *p = *q; }
// CIR-LABEL: @volatile_int(
// CIR: cir.load volatile align(4) atomic(acquire) %{{.*}} : !cir.ptr<!s32i>, !s32i
// CIR: cir.store volatile align(4) atomic(release) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// LLVM-LABEL: @volatile_int(
// LLVM: load atomic volatile i32, ptr %{{.*}} acquire, align 4
// LLVM: store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4

void plain_int(int *p, int *q) { *p = *q; }
// CIR-LABEL: @plain_int(
// CIR-NOT: atomic
// CIR: cir.return
// LLVM-LABEL: @plain_int(
// LLVM-NOT: atomic
// LLVM: ret void

void volatile_float(volatile float *p, volatile float *q) { *p = *q; }
// CIR-LABEL: @volatile_float(
// CIR: cir.load volatile align(4) atomic(acquire) %{{.*}} : !cir.ptr<!cir.float>, !cir.float
// CIR: cir.store volatile align(4) atomic(release) %{{.*}}, %{{.*}} : !cir.float, !cir.ptr<!cir.float>
// LLVM-LABEL: @volatile_float(
// LLVM: load atomic volatile float, ptr %{{.*}} acquire, align 4
// LLVM: store atomic volatile float %{{.*}}, ptr %{{.*}} release, align 4

void volatile_ptr(int *volatile *p, int *volatile *q) { *p = *q; }
// CIR-LABEL: @volatile_ptr(
// CIR: cir.load volatile align(8) atomic(acquire) %{{.*}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR: cir.store volatile align(8) atomic(release) %{{.*}}, %{{.*}} : !cir.ptr<!s32i>, !cir.ptr<!cir.ptr<!s32i>>
// LLVM-LABEL: @volatile_ptr(
// LLVM: load atomic volatile ptr, ptr %{{.*}} acquire, align 8
// LLVM: store atomic volatile ptr %{{.*}}, ptr %{{.*}} release, align 8

void volatile_member(struct foo *p, struct foo *q) { p->x = q->x; }
// CIR-LABEL: @volatile_member(
// CIR: cir.load volatile align(4) atomic(acquire) %{{.*}} : !cir.ptr<!s32i>, !s32i
// CIR: cir.store volatile align(4) atomic(release) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// LLVM-LABEL: @volatile_member(
// LLVM: load atomic volatile i32, ptr %{{.*}} acquire, align 4
// LLVM: store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4

void aggregate(struct foo *p, struct foo *q) { *p = *q; }
// CIR-LABEL: @aggregate(
// CIR: cir.load volatile align(4) atomic(acquire) %{{.*}} : !cir.ptr<!u32i>, !u32i
// CIR: cir.store volatile align(4) atomic(release) %{{.*}}, %{{.*}} : !u32i, !cir.ptr<!u32i>
// LLVM-LABEL: @aggregate(
// LLVM: load atomic volatile i32, ptr %{{.*}} acquire, align 4
// LLVM: store atomic volatile i32 %{{.*}}, ptr %{{.*}} release, align 4

// Wider than a pointer, so this is not made atomic.
void wide_aggregate(struct wide *p, struct wide *q) { *p = *q; }
// CIR-LABEL: @wide_aggregate(
// CIR-NOT: atomic
// CIR: cir.copy %{{.*}} align(4) to %{{.*}} align(4) volatile : !cir.ptr<!rec_wide>
// LLVM-LABEL: @wide_aggregate(
// LLVM-NOT: atomic
// LLVM: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.*}}, ptr align 4 %{{.*}}, i64 16, i1 true)

// Initialization is not atomic, but later accesses are.
int local(void) {
  volatile int x = 1;
  return x;
}
// CIR-LABEL: @local(
// CIR: cir.store volatile align(4) %{{.*}}, %{{.*}} : !s32i, !cir.ptr<!s32i>
// CIR: cir.load volatile align(4) atomic(acquire) %{{.*}} : !cir.ptr<!s32i>, !s32i
// LLVM-LABEL: @local(
// LLVM: store volatile i32 1, ptr %{{.*}}, align 4
// LLVM: load atomic volatile i32, ptr %{{.*}} acquire, align 4
