// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir -mmlir --mlir-print-ir-after=cir-cxxabi-lowering %s -o %t.cir 2> %t.after.log
// RUN: FileCheck %s --input-file=%t.after.log -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck %s --input-file=%t-cir.ll -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck %s --input-file=%t.ll -check-prefix=LLVM

struct Base {
  virtual ~Base();
};

struct Derived : Base {};

void may_throw();

Derived *ptr_in_try(Base *b) {
  try {
    may_throw();
    return dynamic_cast<Derived *>(b);
  } catch (...) {
    return nullptr;
  }
}

// CIR: cir.func {{.*}} @_Z10ptr_in_tryP4Base
// CIR:   cir.try {
// CIR:     cir.call @_Z9may_throwv() : () -> ()
// CIR:     cir.call @__dynamic_cast({{.*}}) nothrow nounwind : (!cir.ptr<!void>, !cir.ptr<!u8i>, !cir.ptr<!u8i>, !s64i) -> !cir.ptr<!void>

// LLVM: define {{.*}} @_Z10ptr_in_tryP4Base({{.*}}) {{.*}}personality ptr @__gxx_personality_v0
// LLVM:   invoke void @_Z9may_throwv()
// LLVM:   call ptr @__dynamic_cast(ptr %{{.*}}, ptr @_ZTI4Base, ptr @_ZTI7Derived, i64 0) [[CALL_NUW:#[0-9]+]]
// LLVM-NOT: invoke ptr @__dynamic_cast
// LLVM: declare ptr @__dynamic_cast(ptr, ptr, ptr, i64) [[FN_ATTRS:#[0-9]+]]

void ref_in_try(Base &b) {
  try {
    (void)dynamic_cast<Derived &>(b);
  } catch (...) {
  }
}

// CIR: cir.func {{.*}} @_Z10ref_in_tryR4Base
// CIR:   cir.try {
// CIR:     cir.call @__dynamic_cast({{.*}}) nothrow nounwind : (!cir.ptr<!void>, !cir.ptr<!u8i>, !cir.ptr<!u8i>, !s64i) -> !cir.ptr<!void>
// CIR:       cir.call @__cxa_bad_cast() {noreturn} : () -> ()

// LLVM: define {{.*}} @_Z10ref_in_tryR4Base({{.*}}) {{.*}}personality ptr @__gxx_personality_v0
// LLVM:   call ptr @__dynamic_cast(ptr %{{.*}}, ptr @_ZTI4Base, ptr @_ZTI7Derived, i64 0) [[CALL_NUW]]
// LLVM:   invoke void @__cxa_bad_cast() [[CALL_NR:#[0-9]+]]

Derived &ref_no_try(Base &b) {
  return dynamic_cast<Derived &>(b);
}

// CIR: cir.func {{.*}} @_Z10ref_no_tryR4Base
// CIR:   cir.call @__dynamic_cast({{.*}}) nothrow nounwind : (!cir.ptr<!void>, !cir.ptr<!u8i>, !cir.ptr<!u8i>, !s64i) -> !cir.ptr<!void>
// CIR:   cir.call @__cxa_bad_cast() {noreturn} : () -> ()

// LLVM: define {{.*}} @_Z10ref_no_tryR4Base
// LLVM:   call ptr @__dynamic_cast(ptr %{{.*}}, ptr @_ZTI4Base, ptr @_ZTI7Derived, i64 0) [[CALL_NUW]]
// LLVM:   call void @__cxa_bad_cast() [[CALL_NR]]

// LLVM: attributes [[FN_ATTRS]] = { nounwind willreturn memory(read) }
// LLVM: attributes [[CALL_NUW]] = { nounwind }
// LLVM: attributes [[CALL_NR]] = { noreturn }
