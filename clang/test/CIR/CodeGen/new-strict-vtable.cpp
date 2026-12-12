// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fstrict-vtable-pointers -O1 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fstrict-vtable-pointers -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fstrict-vtable-pointers -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-nostrict.ll
// RUN: FileCheck --input-file=%t-nostrict.ll %s -check-prefix=NOSTRICT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t-nostrict-ogcg.ll
// RUN: FileCheck --input-file=%t-nostrict-ogcg.ll %s -check-prefix=NOSTRICT

typedef decltype(sizeof(0)) size_t;
void *operator new(size_t, void *p) noexcept { return p; }

struct A {
  virtual void f();
};

void placement(void *buf) {
  new (buf) A;
}

// CIR-LABEL: cir.func {{.*}}@_Z9placementPv
// CIR:         %[[BUF:.*]] = cir.load {{.*}} : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
// CIR:         %[[CAST:.*]] = cir.cast bitcast %[[BUF]] : !cir.ptr<!void> -> !cir.ptr<!rec_A>
// CIR:         %[[L:.*]] = cir.launder %[[CAST]] : !cir.ptr<!rec_A>
// CIR:         cir.call @_ZN1AC1Ev(%[[L]]) nothrow : (!cir.ptr<!rec_A> {llvm.align = 8 : i64, llvm.dereferenceable = 8 : i64, llvm.nonnull, llvm.noundef}) -> ()

// LLVM-LABEL: define dso_local void @_Z9placementPv(ptr noundef %{{.*}})
// LLVM:         %[[BUF:.*]] = load ptr, ptr %{{.*}}
// LLVM:         %[[L:.*]] = call ptr @llvm.launder.invariant.group.p0(ptr %[[BUF]])
// LLVM:         call void @_ZN1AC1Ev(ptr noundef nonnull align 8 dereferenceable(8) %[[L]])

// NOSTRICT-LABEL: define dso_local void @_Z9placementPv(ptr noundef %{{.*}})
// NOSTRICT-NOT: llvm.launder.invariant.group
// NOSTRICT: call void @_ZN1AC1Ev(ptr noundef nonnull align 8 dereferenceable(8) %{{.*}})
