// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-cir %s -o %t-wrapv.cir
// RUN: FileCheck --check-prefix=WRAPV-CIR --input-file=%t-wrapv.cir %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-llvm %s -o %t-wrapv-cir.ll
// RUN: FileCheck --check-prefix=WRAPV-LLVM --input-file=%t-wrapv-cir.ll %s
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -emit-llvm %s -o %t-wrapv.ll
// RUN: FileCheck --check-prefix=WRAPV-LLVM --input-file=%t-wrapv.ll %s

// Zero-sized fields are addressed with a byte offset from the record base.

struct Empty {};
struct S {
  int a;
  [[no_unique_address]] Empty e1;
  int b;
  [[no_unique_address]] Empty e2;
};

Empty *field(S *s) { return &s->e2; }

// CIR-LABEL: cir.func {{.*}} @_Z5fieldP1S(
// CIR:         %[[OFF:.*]] = cir.const #cir.int<8> : !u64i
// CIR:         cir.ptr_stride inbounds %{{.*}}, %[[OFF]] : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>
// WRAPV-CIR-LABEL: cir.func {{.*}} @_Z5fieldP1S(
// WRAPV-CIR:         %[[OFF:.*]] = cir.const #cir.int<8> : !u64i
// WRAPV-CIR:         cir.ptr_stride %{{.*}}, %[[OFF]] : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>

// LLVM-LABEL: define {{.*}} ptr @_Z5fieldP1S(
// LLVM:         getelementptr inbounds i8, ptr %{{.*}}, i64 8
// WRAPV-LLVM-LABEL: define {{.*}} ptr @_Z5fieldP1S(
// WRAPV-LLVM:         getelementptr i8, ptr %{{.*}}, i64 8

// A constant null base (old-style offsetof idiom) does not get inbounds.
Empty *null_base() { return &((S *)0)->e2; }

// CIR-LABEL: cir.func {{.*}} @_Z9null_basev(
// CIR:         %[[OFF:.*]] = cir.const #cir.int<8> : !u64i
// CIR:         cir.ptr_stride %{{.*}}, %[[OFF]] : (!cir.ptr<!u8i>, !u64i) -> !cir.ptr<!u8i>

// LLVM-LABEL: define {{.*}} ptr @_Z9null_basev(
// LLVM:         ret ptr inttoptr (i64 8 to ptr)
