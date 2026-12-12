// RUN: %clang_cc1 -std=c++11 -triple arm64-apple-ios7.0.0 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefixes=CIR
// RUN: %clang_cc1 -std=c++11 -triple arm64-apple-ios7.0.0 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM
// RUN: %clang_cc1 -std=c++11 -triple arm64-apple-ios7.0.0 -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM

// Two parts of the Apple ARM64 C++ ABI (classic's AppleARM64CXXABI, which
// derives from ARMCXXABI):
//  - constructors and destructors return `this`, and
//  - virtual member function pointers use a 32-bit vtable offset: the offset
//    is truncated to 32 bits and zero-extended back before it indexes the
//    vtable.

struct A {
  A();
  virtual ~A();
  virtual void f();
  int x;
};
A::A() : x(1) {}
A::~A() {}
void A::f() {}

void call(A *a, void (A::*pm)()) { (a->*pm)(); }
void make() { A a; }

// CIR-LABEL: cir.func {{.*}}@_ZN1AC2Ev(%{{.*}}: !cir.ptr<!rec_A> {{{.*}}llvm.returned}
// CIR:         cir.return implicit %{{.*}} : !cir.ptr<!rec_A>
// CIR-LABEL: cir.func {{.*}}@_ZN1AD2Ev(%{{.*}}: !cir.ptr<!rec_A> {{{.*}}llvm.returned}
// CIR:         cir.return implicit %{{.*}} : !cir.ptr<!rec_A>
// CIR-LABEL: cir.func {{.*}}@_Z4makev(
// CIR:         cir.call @_ZN1AC1Ev(%{{.*}}) : ({{.*}}) -> (!cir.ptr<!rec_A> {llvm.noundef})
// CIR:         cir.call @_ZN1AD1Ev(%{{.*}}) nothrow : ({{.*}}) -> (!cir.ptr<!rec_A> {llvm.noundef})

// LLVM-LABEL: define {{.*}}ptr @_ZN1AC2Ev(ptr {{.*}}returned {{.*}}%{{.*}})
// LLVM:         ret ptr %{{.*}}
// LLVM-LABEL: define {{.*}}ptr @_ZN1AD2Ev(ptr {{.*}}returned {{.*}}%{{.*}})
// LLVM:         ret ptr %{{.*}}
// LLVM-LABEL: define {{.*}}void @_Z4callP1AMS_FvvE(
// LLVM:         trunc i64 %{{.*}} to i32
// LLVM-NEXT:    zext i32 %{{.*}} to i64
// LLVM-NEXT:    getelementptr i8, ptr %{{.*}}, i64 %{{.*}}
// LLVM-LABEL: define {{.*}}void @_Z4makev(
// LLVM:         call {{.*}}ptr @_ZN1AC1Ev(
// LLVM:         call {{.*}}ptr @_ZN1AD1Ev(
