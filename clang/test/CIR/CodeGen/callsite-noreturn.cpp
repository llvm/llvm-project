// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

namespace std {
struct type_info;
}
struct A {
  virtual ~A();
};
void may_throw();

void throw_call() { throw 1; }

// CIR-LABEL: cir.func {{.*}}@_Z10throw_callv()
// CIR:         cir.throw %{{.*}} : !cir.ptr<!s32i>, @_ZTIi
// CIR-NEXT:    cir.unreachable

// LLVM-LABEL: define dso_local void @_Z10throw_callv()
// LLVM:         call void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null) [[NR:#[0-9]+]]
// LLVM-NEXT:    unreachable

void throw_invoke() {
  try {
    throw 1;
  } catch (int) {
    throw;
  }
}

// LLVM-LABEL: define dso_local void @_Z12throw_invokev()
// LLVM:         invoke void @__cxa_throw(ptr %{{.*}}, ptr @_ZTIi, ptr null) [[NR]]
// LLVM:         invoke void @__cxa_rethrow() [[NR]]

void rethrow_invoke() {
  try {
    may_throw();
  } catch (...) {
    throw;
  }
}

// LLVM-LABEL: define dso_local void @_Z14rethrow_invokev()
// LLVM:         invoke void @__cxa_rethrow() [[NR]]

struct B : A {};
B &bad_cast(A &a) { return dynamic_cast<B &>(a); }

// CIR-LABEL: cir.func {{.*}}@_Z8bad_castR1A(
// CIR:         cir.call @__cxa_bad_cast() {noreturn} : () -> ()
// CIR-NEXT:    cir.unreachable

// LLVM-LABEL: define dso_local noundef nonnull align 8 dereferenceable(8) ptr @_Z8bad_castR1A(
// LLVM:         call void @__cxa_bad_cast() [[NR]]
// LLVM-NEXT:    unreachable

// LLVM: declare void @__cxa_bad_cast(){{$}}

// LLVM: attributes [[NR]] = { noreturn }
