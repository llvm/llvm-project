// RUN: %clang_cc1 -triple mips64-unknown-linux-gnu -std=c++17 -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --check-prefix=CIR-BEFORE --input-file=%t-before.cir %s
// RUN: FileCheck --check-prefix=CIR-AFTER --input-file=%t.cir %s
// RUN: %clang_cc1 -triple mips64-unknown-linux-gnu -std=c++17 -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple mips64-unknown-linux-gnu -std=c++17 -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

struct Foo {
  Foo();
  ~Foo();
  void m1(int);
  virtual void m2(int);
};

// The static local guard (see static_local below) is a 64-bit guard.
// LLVM-DAG: @_ZGVZ12static_localvE1a = internal global i64 0
// OGCG-DAG: @_ZGVZ12static_localvE1a = internal global i64 0

// Non-virtual: {function pointer, adjustment}.
void (Foo::*m1_ptr)(int) = &Foo::m1;
// CIR-BEFORE: cir.global external @m1_ptr = #cir.method<@_ZN3Foo2m1Ei>
// CIR-AFTER: cir.global external @m1_ptr = #cir.const_record<{#cir.global_view<@_ZN3Foo2m1Ei> : !s64i, #cir.int<0> : !s64i}>
// LLVM-DAG: @m1_ptr = global { i64, i64 } { i64 ptrtoint (ptr @_ZN3Foo2m1Ei to i64), i64 0 }

// Virtual: {vtable offset, adjustment | 1}.
void (Foo::*m2_ptr)(int) = &Foo::m2;
// CIR-BEFORE: cir.global external @m2_ptr = #cir.method<vtable_index = 0>
// CIR-AFTER: cir.global external @m2_ptr = #cir.const_record<{#cir.int<0> : !s64i, #cir.int<1> : !s64i}>
// LLVM-DAG: @m2_ptr = global { i64, i64 } { i64 0, i64 1 }

void call_local(Foo *f) {
  void (Foo::*p)(int) = &Foo::m2;
  (f->*p)(1);
}

// The ARM-style representation shifts the adjustment right by one, and tests
// the low bit of the adjustment (not of the function pointer field).
// LLVM: define {{.*}} void @_Z10call_localP3Foo(
// LLVM:   %[[ADJ:.*]] = extractvalue { i64, i64 } {{.*}}, 1
// LLVM:   ashr i64 %[[ADJ]], 1
// LLVM:   and i64 %[[ADJ]], 1

int bar();

// Static local guards are the generic Itanium 64-bit guard, with the
// "guard byte" test of the first byte (not the ARM bit 0 test).
void static_local() {
  static int a = bar();
}

// LLVM: define {{.*}} void @_Z12static_localv()
// LLVM:   load atomic i8, ptr @_ZGVZ12static_localvE1a acquire
// LLVM:   icmp eq i8 %{{.*}}, 0
// LLVM:   call i32 @__cxa_guard_acquire(ptr @_ZGVZ12static_localvE1a)

// Constructors and destructors do not return `this` on MIPS.
void ctor_dtor() {
  Foo f;
}

// LLVM: define {{.*}} void @_Z9ctor_dtorv()
// LLVM:   call void @_ZN3FooC1Ev(ptr
// LLVM:   call void @_ZN3FooD1Ev(ptr
