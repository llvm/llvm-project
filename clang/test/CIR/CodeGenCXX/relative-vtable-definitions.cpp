// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-arm-cir.ll
// RUN: FileCheck --input-file=%t-arm-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t-arm.ll
// RUN: FileCheck --input-file=%t-arm.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -fvisibility=hidden -fclangir -emit-llvm %s -o %t-hidden-cir.ll
// RUN: FileCheck --input-file=%t-hidden-cir.ll --check-prefix=HIDDEN %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -fvisibility=hidden -emit-llvm %s -o %t-hidden.ll
// RUN: FileCheck --input-file=%t-hidden.ll --check-prefix=HIDDEN %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -mconstructor-aliases -fclangir -emit-llvm %s -o %t-alias-cir.ll
// RUN: FileCheck --input-file=%t-alias-cir.ll --check-prefix=ALIAS %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -mconstructor-aliases -emit-llvm %s -o %t-alias.ll
// RUN: FileCheck --input-file=%t-alias.ll --check-prefix=ALIAS %s

struct A {
  virtual void f();
  virtual void g() = 0;
  int a;
};

struct B {
  virtual void h();
  int b;
};

struct C : A, B {
  void f() override;
  void g() override;
  void h() override;
};

void A::f() {}
void B::h() {}
void C::f() {}
void C::g() {}
void C::h() {}

struct V {
  virtual ~V();
  int v;
};

struct D : virtual V {
  D();
};

D::D() {}

// With constructor aliases, the complete destructor is an alias of the base
// one.
struct F {
  virtual ~F();
  virtual void f();
};

F::~F() {}
void F::f() {}

namespace {
struct E {
  virtual void f();
};
void E::f() {}
} // namespace

void *makeE() { return new E; }


// CIR: cir.global {{.*}}@_ZTV1A = #cir.vtable<{#cir.const_array<[#cir.ptr<null> : !cir.ptr<!u8i>, #cir.ptr<null> : !cir.ptr<!u8i>, #cir.global_view<@_ZN1A1fEv> : !cir.ptr<!u8i>, #cir.global_view<@__cxa_pure_virtual> : !cir.ptr<!u8i>]> : !cir.array<!cir.ptr<!u8i> x 4>}, address_points = [#cir.address_point<index = 0, offset = 2>]>

// The vtables that can be preempted are defined under a local name, as the
// offsets in them have to be to a symbol that cannot be. Their own names are
// aliases to that.
// LLVM-DAG: @_ZTV1A.local = internal unnamed_addr constant { [4 x i32] } { [4 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1A1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1A.local, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @__cxa_pure_virtual to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1A.local, i64 8) to i64)) to i32)] }, align 4
// LLVM-DAG: @_ZTV1B.local = internal unnamed_addr constant { [3 x i32] } { [3 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1B1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1B.local, i64 8) to i64)) to i32)] }, align 4
// LLVM-DAG: @_ZTV1C.local = internal unnamed_addr constant { [5 x i32], [3 x i32] } { [5 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1C1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C.local, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1C1gEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C.local, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1C1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C.local, i64 8) to i64)) to i32)], [3 x i32] [i32 -16, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZThn16_N1C1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C.local, i64 28) to i64)) to i32)] }, align 4
// LLVM-DAG: @_ZTV1D.local = linkonce_odr hidden unnamed_addr constant { [5 x i32], [5 x i32] } { [5 x i32] [i32 8, i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1DD1Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D.local, i64 12) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1DD0Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D.local, i64 12) to i64)) to i32)], [5 x i32] [i32 -8, i32 -8, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZTv0_n12_N1DD1Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D.local, i64 32) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZTv0_n12_N1DD0Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D.local, i64 32) to i64)) to i32)] }, comdat($_ZTV1D), align 4
// LLVM-DAG: @_ZTVN12_GLOBAL__N_11EE = internal unnamed_addr constant { [3 x i32] } { [3 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN12_GLOBAL__N_11E1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN12_GLOBAL__N_11EE, i64 8) to i64)) to i32)] }, align 4
// LLVM-DAG: @_ZTV1A = unnamed_addr alias { [4 x i32] }, ptr @_ZTV1A.local
// LLVM-DAG: @_ZTV1B = unnamed_addr alias { [3 x i32] }, ptr @_ZTV1B.local
// LLVM-DAG: @_ZTV1C = unnamed_addr alias { [5 x i32], [3 x i32] }, ptr @_ZTV1C.local
// LLVM-DAG: @_ZTV1D = linkonce_odr unnamed_addr alias { [5 x i32], [5 x i32] }, ptr @_ZTV1D.local

// A VTT refers to the vtable by the name it is defined under, as the
// constructors do.
// LLVM-DAG: @_ZTT1D = linkonce_odr unnamed_addr constant [2 x ptr] [ptr getelementptr inbounds{{( nuw)?}} inrange(-12, 8) (i8, ptr @_ZTV1D.local, i64 12), ptr getelementptr inbounds{{( nuw)?}} inrange(-12, 8) (i8, ptr @_ZTV1D.local, i64 32)], comdat, align 8

// With hidden visibility the vtables cannot be preempted to begin with, so they
// are not aliased.
// HIDDEN-DAG: @_ZTV1A = hidden unnamed_addr constant { [4 x i32] } { [4 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1A1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1A, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @__cxa_pure_virtual to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1A, i64 8) to i64)) to i32)] }, align 4
// HIDDEN-DAG: @_ZTV1B = hidden unnamed_addr constant { [3 x i32] } { [3 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1B1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1B, i64 8) to i64)) to i32)] }, align 4
// HIDDEN-DAG: @_ZTV1C = hidden unnamed_addr constant { [5 x i32], [3 x i32] } { [5 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1C1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1C1gEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1C1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C, i64 8) to i64)) to i32)], [3 x i32] [i32 -16, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZThn16_N1C1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1C, i64 28) to i64)) to i32)] }, align 4
// HIDDEN-DAG: @_ZTV1D = linkonce_odr hidden unnamed_addr constant { [5 x i32], [5 x i32] } { [5 x i32] [i32 8, i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1DD1Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D, i64 12) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1DD0Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D, i64 12) to i64)) to i32)], [5 x i32] [i32 -8, i32 -8, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZTv0_n12_N1DD1Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D, i64 32) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZTv0_n12_N1DD0Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1D, i64 32) to i64)) to i32)] }, comdat, align 4
// HIDDEN-DAG: @_ZTVN12_GLOBAL__N_11EE = internal unnamed_addr constant { [3 x i32] } { [3 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN12_GLOBAL__N_11E1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN12_GLOBAL__N_11EE, i64 8) to i64)) to i32)] }, align 4

// The entry of an alias is the function that it is an alias of, like in classic
// codegen, and not the alias.
// ALIAS-DAG: @_ZTV1F.local = internal unnamed_addr constant { [5 x i32] } { [5 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1FD2Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1F.local, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1FD0Ev to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1F.local, i64 8) to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1F1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTV1F.local, i64 8) to i64)) to i32)] }, align 4
// ALIAS-DAG: @_ZN1FD1Ev = unnamed_addr alias void (ptr), ptr @_ZN1FD2Ev
