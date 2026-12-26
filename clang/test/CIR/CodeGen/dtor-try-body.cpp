// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexceptions -fcxx-exceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexceptions -fcxx-exceptions -fclangir -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexceptions -fcxx-exceptions -fclangir -O1 -fstrict-vtable-pointers -DSTRICT_VTABLE_POINTERS -emit-llvm %s -o %t.strict.ll

void body();
void handler() noexcept;

struct Base {
  ~Base();
};

struct Member {
  ~Member() noexcept(false);
};

struct Rethrow : Base {
  Member member;
  ~Rethrow() noexcept(false);
};

Rethrow::~Rethrow() noexcept(false) try {
  body();
} catch (...) {
  handler();
}

// CIR-LABEL: cir.func {{.*}} @_ZN7RethrowD2Ev(
// CIR:         cir.try {
// CIR:           cir.cleanup.scope {
// CIR:             cir.cleanup.scope {
// CIR:               cir.call @_Z4bodyv(
// CIR:             } cleanup all {
// CIR:               cir.call @_ZN6MemberD1Ev(
// CIR:           } cleanup all {
// CIR:             cir.call @_ZN4BaseD2Ev(
// CIR:         } catch all
// CIR:           cir.begin_catch
// CIR:           cir.call @_Z7handlerv(
// CIR:           cir.throw
// CIR:           cir.end_catch

// LLVM-LABEL: define {{.*}} void @_ZN7RethrowD2Ev(
// LLVM:         invoke void @_Z4bodyv()
// LLVM-NEXT:          to label %{{[^ ]+}} unwind label %[[BODY_UNWIND:[^ ]+]]
// LLVM:         invoke void @_ZN6MemberD1Ev(
// LLVM-NEXT:          to label %{{[^ ]+}} unwind label %[[MEMBER_UNWIND:[^ ]+]]
// LLVM:       [[BODY_UNWIND]]:
// LLVM:         landingpad
// LLVM:         invoke void @_ZN6MemberD1Ev(
// LLVM-NEXT:          to label %[[MEMBER_OK:[^ ]+]] unwind label %{{[^ ]+}}
// LLVM:       [[MEMBER_OK]]:
// LLVM:         br label %[[BASE_CLEANUP:[^ ]+]]
// LLVM:       [[MEMBER_UNWIND]]:
// LLVM:         landingpad
// LLVM:         br label %[[BASE_CLEANUP]]
// LLVM:       [[BASE_CLEANUP]]:
// LLVM:         call void @_ZN4BaseD2Ev(
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_Z7handlerv(
// LLVM:         invoke void @__cxa_rethrow()
// LLVM:         call void @__cxa_end_catch()
// LLVM:         resume

struct Consume {
  Member member;
  ~Consume() noexcept(false);
};

// The throwing member destructor requires a handler even with an empty body.
Consume::~Consume() noexcept(false) try {
} catch (...) {
  handler();
  return;
}

// CIR-LABEL: cir.func {{.*}} @_ZN7ConsumeD2Ev(
// CIR:         cir.try {
// CIR:           cir.cleanup.scope {
// CIR:           } cleanup all {
// CIR:             cir.call @_ZN6MemberD1Ev(
// CIR:         } catch all
// CIR:           cir.begin_catch
// CIR:           cir.call @_Z7handlerv(
// CIR-NEXT:      cir.return
// CIR:           cir.end_catch

// LLVM-LABEL: define {{.*}} void @_ZN7ConsumeD2Ev(
// LLVM:         invoke void @_ZN6MemberD1Ev(
// LLVM-NEXT:          to label %{{[^ ]+}} unwind label %[[UNWIND:[^ ]+]]
// LLVM:       [[UNWIND]]:
// LLVM:         landingpad
// LLVM-NEXT:          catch ptr null
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_Z7handlerv(
// LLVM-NOT:     @__cxa_rethrow
// LLVM:         call void @__cxa_end_catch()
// LLVM:         ret void

struct WithVirtualBase : virtual Member {
  ~WithVirtualBase() noexcept(false);
};

WithVirtualBase::~WithVirtualBase() noexcept(false) try {
} catch (...) {
  handler();
}

// The base variant leaves virtual base destruction to the complete variant.
// CIR-LABEL: cir.func {{.*}} @_ZN15WithVirtualBaseD2Ev(
// CIR-NOT:     cir.call @_ZN6MemberD2Ev(
// CIR:         cir.return
// CIR-LABEL: cir.func {{.*}} @_ZN15WithVirtualBaseD1Ev(
// CIR:         cir.try {
// CIR:         } cleanup all {
// CIR:           cir.call @_ZN6MemberD2Ev(
// CIR:         } catch all
// CIR:           cir.call @_Z7handlerv(
// CIR:           cir.throw

// LLVM-LABEL: define {{.*}} void @_ZN15WithVirtualBaseD1Ev(
// LLVM:         invoke void @_ZN6MemberD2Ev(
// LLVM-NEXT:          to label %{{[^ ]+}} unwind label %[[VBASE_UNWIND:[^ ]+]]
// LLVM:       [[VBASE_UNWIND]]:
// LLVM:         landingpad
// LLVM-NEXT:          catch ptr null
// LLVM:         call void @_Z7handlerv(
// LLVM:         invoke void @__cxa_rethrow()

// Strict vtable pointers for fields of dynamic classes are unimplemented in CIR.
#ifndef STRICT_VTABLE_POINTERS
struct VirtualBaseWithMember : virtual Member {
  Member member;
  ~VirtualBaseWithMember() noexcept(false);
};

VirtualBaseWithMember::~VirtualBaseWithMember() noexcept(false) try {
} catch (...) {
  handler();
}
#endif

// CIR-LABEL: cir.func {{.*}} @_ZN21VirtualBaseWithMemberD2Ev(
// CIR:         cir.try {
// CIR:           cir.call @_ZN6MemberD1Ev(
// CIR-NOT:       cir.call @_ZN6MemberD2Ev(
// CIR:         } catch all
// CIR:           cir.call @_Z7handlerv(
// CIR:           cir.throw

// CIR-LABEL: cir.func {{.*}} @_ZN21VirtualBaseWithMemberD1Ev(
// CIR:         cir.try {
// CIR:           cir.cleanup.scope {
// CIR:             cir.cleanup.scope {
// CIR:             } cleanup all {
// CIR:               cir.call @_ZN6MemberD1Ev(
// CIR:           } cleanup all {
// CIR:             cir.call @_ZN6MemberD2Ev(
// CIR:         } catch all
// CIR:           cir.call @_Z7handlerv(
// CIR:           cir.throw

// LLVM-LABEL: define {{.*}} void @_ZN21VirtualBaseWithMemberD1Ev(
// LLVM:         invoke void @_ZN6MemberD1Ev(
// LLVM-NEXT:          to label %{{[^ ]+}} unwind label %[[FIELD_UNWIND:[^ ]+]]
// LLVM:         invoke void @_ZN6MemberD2Ev(
// LLVM-NEXT:          to label %{{[^ ]+}} unwind label %[[VIRTUAL_UNWIND:[^ ]+]]
// LLVM:       [[FIELD_UNWIND]]:
// LLVM:         landingpad
// LLVM:         invoke void @_ZN6MemberD2Ev(
// LLVM-NEXT:          to label %[[VIRTUAL_OK:[^ ]+]] unwind label %[[DOUBLE_THROW:[^ ]+]]
// LLVM:       [[VIRTUAL_OK]]:
// LLVM:         br label %[[SHARED_HANDLER:[^ ]+]]
// LLVM:       [[DOUBLE_THROW]]:
// LLVM:         landingpad
// LLVM:         call void @__clang_call_terminate(
// LLVM:       [[VIRTUAL_UNWIND]]:
// LLVM:         landingpad
// LLVM:         br label %[[SHARED_HANDLER]]
// LLVM:       [[SHARED_HANDLER]]:
// LLVM:         call ptr @__cxa_begin_catch(
// LLVM:         call void @_Z7handlerv(
// LLVM:         invoke void @__cxa_rethrow()
