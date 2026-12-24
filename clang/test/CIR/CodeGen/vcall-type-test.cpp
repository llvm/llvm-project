// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fwhole-program-vtables -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -flto -flto-unit -fclangir -emit-cir %s -o %t-nowpv.cir
// RUN: FileCheck --check-prefix=NOWPV --input-file=%t-nowpv.cir %s

// NOWPV-NOT: cir.vtable.type_test

struct Public {
  virtual int f();
};

struct __attribute__((visibility("hidden"))) Hidden {
  virtual int f();
};

struct [[clang::lto_visibility_public]] ForcedPublic {
  virtual int f();
};

struct Derived : Public {};

namespace {
struct Local {
  virtual int f();
};
struct LocalDerived : Local {
  int f() override;
};
} // namespace

int Local::f() { return 1; }
int LocalDerived::f() { return 2; }

Local *local;
void makeLocal(bool b) { local = b ? new Local : new LocalDerived; }

int callPublic(Public *p) { return p->f(); }

// CIR-LABEL: cir.func {{.*}} @_Z10callPublicP6Public(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         %[[TEST:.*]] = cir.vtable.type_test %[[VPTR]], "_ZTS6Public" public : !cir.vptr
// CIR:         cir.assume %[[TEST]] : !cir.bool
// CIR:         cir.vtable.get_virtual_fn %[[VPTR]][0]

// LLVM-LABEL: define {{.*}} @_Z10callPublicP6Public(
// LLVM:         %[[TEST:.*]] = call i1 @llvm.public.type.test(ptr %{{.*}}, metadata !"_ZTS6Public")
// LLVM:         call void @llvm.assume(i1 %[[TEST]])

int callHidden(Hidden *p) { return p->f(); }

// CIR-LABEL: cir.func {{.*}} @_Z10callHiddenP6Hidden(
// CIR:         cir.vtable.type_test %{{.*}}, "_ZTS6Hidden" : !cir.vptr

// LLVM-LABEL: define {{.*}} @_Z10callHiddenP6Hidden(
// LLVM:         %[[TEST:.*]] = call i1 @llvm.type.test(ptr %{{.*}}, metadata !"_ZTS6Hidden")
// LLVM:         call void @llvm.assume(i1 %[[TEST]])

int callForcedPublic(ForcedPublic *p) { return p->f(); }

// CIR-LABEL: cir.func {{.*}} @_Z16callForcedPublicP12ForcedPublic(
// CIR-NOT:     cir.vtable.type_test
// CIR:         cir.return

// LLVM-LABEL: define {{.*}} @_Z16callForcedPublicP12ForcedPublic(
// LLVM-NOT:     type.test
// LLVM:         ret i32

// The type id is the one of the class of the object, not of the class that
// declares the function.
int callDerived(Derived *p) { return p->f(); }

// CIR-LABEL: cir.func {{.*}} @_Z11callDerivedP7Derived(
// CIR:         cir.vtable.type_test %{{.*}}, "_ZTS7Derived" public : !cir.vptr

// LLVM-LABEL: define {{.*}} @_Z11callDerivedP7Derived(
// LLVM:         call i1 @llvm.public.type.test(ptr %{{.*}}, metadata !"_ZTS7Derived")

int callLocal() { return local->f(); }

// CIR-LABEL: cir.func {{.*}} @_Z9callLocalv(
// CIR:         cir.vtable.type_test %{{.*}}, "_ZTSN12_GLOBAL__N_15LocalE" internal : !cir.vptr

// LLVM-LABEL: define {{.*}} @_Z9callLocalv(
// LLVM:         call i1 @llvm.type.test(ptr %{{.*}}, metadata ![[LOCAL:[0-9]+]])

// The type id of an internal class is the distinct node of its vtable.
// LLVM: !{i64 16, ![[LOCAL]]}
// LLVM: ![[LOCAL]] = distinct !{}
