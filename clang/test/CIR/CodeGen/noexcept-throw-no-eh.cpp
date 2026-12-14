// RUN: %clang_cc1 -std=c++14 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -Wno-exceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR --implicit-check-not=personality
// RUN: %clang_cc1 -std=c++14 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -Wno-exceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM --implicit-check-not=personality
// RUN: %clang_cc1 -std=c++14 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -Wno-exceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM --implicit-check-not=personality


// With -fcxx-exceptions but without -fexceptions (no EH tables), calls are
// never invokes and no personality function is attached. That includes the
// terminate/filter scopes of non-throwing exception specifications: a throw in
// such a function is a plain call to __cxa_throw.

void may_throw();

void noexcept_throw() noexcept { throw 1; }

// CIR-LABEL: cir.func {{.*}}@_Z14noexcept_throwv()
// CIR-NOT:     cir.try
// CIR:         cir.throw %{{.*}} : !cir.ptr<!s32i>, @_ZTIi
// CIR-NEXT:    cir.unreachable

// LLVM-LABEL: define dso_local void @_Z14noexcept_throwv() #{{[0-9]+}} {
// LLVM:         call void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM-NEXT:    unreachable
// LLVM-NOT:   __clang_call_terminate

// Dynamic specifications (a filter, and 'throw()' before C++17) behave the same.
void dynamic_throw() throw() { throw 1; }

// LLVM-LABEL: define dso_local void @_Z13dynamic_throwv() #{{[0-9]+}} {
// LLVM:         call void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM-NEXT:    unreachable

void filter_throw() throw(int) { throw 1; }

// LLVM-LABEL: define dso_local void @_Z12filter_throwv() #{{[0-9]+}} {
// LLVM:         call void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM-NEXT:    unreachable

// A function without a specification is unchanged.
void plain_throw() { throw 1; }

// LLVM-LABEL: define dso_local void @_Z11plain_throwv() #{{[0-9]+}} {
// LLVM:         call void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)

// An implicitly noexcept destructor with a throw in its body.
struct S {
  ~S() { throw 1; }
};
void dtor_user() { S s; }

// LLVM-LABEL: define linkonce_odr void @_ZN1SD2Ev(ptr noundef nonnull align 1 dereferenceable(1) %{{.*}}) unnamed_addr #{{[0-9]+}} comdat align 2 {
// LLVM:         call void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null)
// LLVM-NEXT:    unreachable
