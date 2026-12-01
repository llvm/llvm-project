// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// Vtable pointer accesses use a type descriptor that hangs directly from the
// TBAA root, so they do not alias any user-visible memory.

struct A {
  A();
  virtual int f();
};
struct B final : A {
  B();
  int f() override;
};

// CIR-DAG: #[[VPTR:.*]] = #cir.tbaa_vtable_pointer
// CIR-DAG: #[[VPTR_TAG:.*]] = #cir.tbaa_tag<base = #[[VPTR]], access = #[[VPTR]], offset = 0>

A::A() {}

// CIR-LABEL: cir.func {{.*}}@_ZN1AC2Ev
// CIR: cir.store {{.*}} : !cir.vptr, !cir.ptr<!cir.vptr> tbaa(#[[VPTR_TAG]])

// LLVM-LABEL: define {{.*}}void @_ZN1AC2Ev(
// LLVM: store ptr getelementptr {{.*}}@_ZTV1A{{.*}}, ptr %{{.*}}, align 8, !tbaa [[VPTR_TAG:![0-9]+]]

int call(A *a) { return a->f(); }

// CIR-LABEL: cir.func {{.*}}@_Z4callP1A
// CIR: cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr tbaa(#[[VPTR_TAG]])

// LLVM-LABEL: define {{.*}}i32 @_Z4callP1A(
// LLVM: load ptr, ptr %{{.*}}, align 8, !tbaa [[VPTR_TAG]]

// An exact dynamic_cast compares the vtable pointer against the expected one.
B *cast(A *a) { return dynamic_cast<B *>(a); }

// CIR-LABEL: cir.func {{.*}}@_Z4castP1A
// CIR: cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr tbaa(#[[VPTR_TAG]])

// LLVM-LABEL: define {{.*}}ptr @_Z4castP1A(
// LLVM: load ptr, ptr %{{.*}}, align 8, !tbaa [[VPTR_TAG]]

// LLVM-DAG: [[ROOT:![0-9]+]] = !{!"Simple C++ TBAA"}
// LLVM-DAG: [[VPTR:![0-9]+]] = !{!"vtable pointer", [[ROOT]], i64 0}
// LLVM-DAG: [[VPTR_TAG]] = !{[[VPTR]], [[VPTR]], i64 0}
