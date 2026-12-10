// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --input-file=%t-before.cir %s -check-prefix=CIR-BEFORE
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

// CIR-BEFORE-DAG: #[[VPTR:.*]] = #cir.tbaa_vtable_pointer
// CIR-BEFORE-DAG: #[[VPTR_TAG:.*]] = #cir.tbaa_tag<base = #[[VPTR]], access = #[[VPTR]], offset = 0>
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

struct D : A { D(); };
struct E : A { E(); };
struct H final : D, E { H(); };
H *castMostDerived(A *a) { return dynamic_cast<H *>(a); }

// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z15castMostDerivedP1A
// CIR-BEFORE: cir.dyn_cast ptr %{{.+}} : !cir.ptr<!rec_A> -> !cir.ptr<!void> tbaa(#[[VPTR_TAG]])
// CIR-BEFORE: cir.load align(8) %{{.+}} : !cir.ptr<!cir.vptr>, !cir.vptr{{( loc.*)?$}}

// CIR-LABEL: cir.func {{.*}}@_Z15castMostDerivedP1A
// CIR: cir.load align(8) %{{.+}} : !cir.ptr<!cir.vptr>, !cir.vptr tbaa(#[[VPTR_TAG]])
// CIR: cir.load align(8) %{{.+}} : !cir.ptr<!cir.vptr>, !cir.vptr{{( loc.*)?$}}

// LLVM-LABEL: define {{.*}}ptr @_Z15castMostDerivedP1A(
// LLVM: load ptr, ptr %{{.*}}, align 8, !tbaa [[VPTR_TAG]]
// LLVM: load i64, ptr %{{.*}}, align 8{{$}}
// LLVM: load ptr, ptr %{{.*}}, align 8{{$}}

// Casting to void * loads the vtable pointer to find the offset to the top.
void *castToVoid(A *a) { return dynamic_cast<void *>(a); }

// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z10castToVoidP1A
// CIR-BEFORE: cir.dyn_cast ptr %{{.+}} : !cir.ptr<!rec_A> -> !cir.ptr<!void> tbaa(#[[VPTR_TAG]])

// CIR-LABEL: cir.func {{.*}}@_Z10castToVoidP1A
// CIR: cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr tbaa(#[[VPTR_TAG]])

// LLVM-LABEL: define {{.*}}ptr @_Z10castToVoidP1A(
// LLVM: load ptr, ptr %{{.*}}, align 8, !tbaa [[VPTR_TAG]]

// Calling a virtual method through a member function pointer loads the
// vtable pointer.
int callMemPtr(A *a, int (A::*m)()) { return (a->*m)(); }

// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z10callMemPtrP1AMS_FivE
// CIR-BEFORE: cir.get_method %{{.+}}, %{{.+}} : (!cir.method<!cir.func<(!cir.ptr<!rec_A>) -> !s32i> in !rec_A>, !cir.ptr<!rec_A>) -> (!cir.ptr<!cir.func<(!cir.ptr<!void>) -> !s32i>>, !cir.ptr<!void>) tbaa(#[[VPTR_TAG]])

// CIR-LABEL: cir.func {{.*}}@_Z10callMemPtrP1AMS_FivE
// CIR: cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr tbaa(#[[VPTR_TAG]])

// LLVM-LABEL: define {{.*}}i32 @_Z10callMemPtrP1AMS_FivE(
// LLVM: load ptr, ptr %{{.*}}, align 8, !tbaa [[VPTR_TAG]]

// LLVM-DAG: [[ROOT:![0-9]+]] = !{!"Simple C++ TBAA"}
// LLVM-DAG: [[VPTR:![0-9]+]] = !{!"vtable pointer", [[ROOT]], i64 0}
// LLVM-DAG: [[VPTR_TAG]] = !{[[VPTR]], [[VPTR]], i64 0}
