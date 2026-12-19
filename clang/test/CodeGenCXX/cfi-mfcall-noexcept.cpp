// RUN: %clang_cc1 -triple x86_64-unknown-linux -flto=thin -flto-unit -fsanitize=cfi-mfcall -fsanitize-trap=cfi-mfcall -fvisibility=hidden -emit-llvm -std=c++17 -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux -flto=thin -flto-unit -fwhole-program-vtables -emit-llvm -std=c++17 -o - %s | FileCheck %s --check-prefix=WPV

// Tests that top-level exception specifications are stripped from member
// function pointer types when forming CFI and whole-program-vtables type
// metadata identifiers (matching C++17 [conv.fctptr]).

struct S {
  void f() noexcept;
  void fc() const noexcept;
  void fl() & noexcept;
  void fr() && noexcept;
  void fd() throw();
  void fparam(void (*)() noexcept) noexcept;
};

struct Base {
  virtual void v();
  virtual void vn() noexcept;
};

struct Derived : Base {
  void v() noexcept override;
  void vn() noexcept override;
};

namespace {
struct Local {
  void f() noexcept;
};
} // namespace

// CHECK-NOT: !"_ZTSM1SDoF
// CHECK-NOT: !"_ZTSM1SKDoF
// CHECK-NOT: !"_ZTSM1SRDoF
// CHECK-NOT: !"_ZTSM1SODoF
// CHECK-NOT: !"_ZTSM4BaseDoF
// CHECK-NOT: !"_ZTSM7DerivedDoF
// WPV-NOT: !"_ZTSM1SDoF
// WPV-NOT: !"_ZTSM4BaseDoF
// WPV-NOT: !"_ZTSM7DerivedDoF

// CHECK-DAG: @_ZTV7Derived = {{.*}}!type [[BASE_TYPE:![0-9]+]], !type [[DERIVED_BASE_V:![0-9]+]], !type [[DERIVED_BASE_VN:![0-9]+]], !type [[DERIVED_TYPE:![0-9]+]], !type [[DERIVED_V:![0-9]+]], !type [[DERIVED_VN:![0-9]+]]
// WPV-DAG: @_ZTV7Derived = {{.*}}!type [[WPV_BASE_TYPE:![0-9]+]], !type [[WPV_DERIVED_BASE_V:![0-9]+]], !type [[WPV_DERIVED_BASE_VN:![0-9]+]], !type [[WPV_DERIVED_TYPE:![0-9]+]], !type [[WPV_DERIVED_V:![0-9]+]], !type [[WPV_DERIVED_VN:![0-9]+]]

// CHECK-LABEL: define{{.*}} void @_Z17call_non_noexceptP1SMS_FvvE(
// WPV-LABEL: define{{.*}} void @_Z17call_non_noexceptP1SMS_FvvE(
void call_non_noexcept(S *s, void (S::*p)()) {
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE.virtual")
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE")
  // WPV: call i1 @llvm.public.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE.virtual")
  (s->*p)();
}

// CHECK-LABEL: define{{.*}} void @_Z13call_noexceptP1SMS_DoFvvE(
// WPV-LABEL: define{{.*}} void @_Z13call_noexceptP1SMS_DoFvvE(
void call_noexcept(S *s, void (S::*p)() noexcept) {
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE.virtual")
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE")
  // WPV: call i1 @llvm.public.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE.virtual")
  (s->*p)();
}

using NoexceptFn = void() noexcept;

// CHECK-LABEL: define{{.*}} void @_Z12call_typedefP1SMS_DoFvvE(
void call_typedef(S *s, NoexceptFn S::*p) {
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE.virtual")
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM1SFvvE")
  (s->*p)();
}

// CHECK-LABEL: define{{.*}} void @_Z9call_baseP4BaseMS_FvvEMS_DoFvvE(
// WPV-LABEL: define{{.*}} void @_Z9call_baseP4BaseMS_FvvEMS_DoFvvE(
void call_base(Base *b, void (Base::*p)(), void (Base::*pn)() noexcept) {
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM4BaseFvvE.virtual")
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM4BaseFvvE")
  // WPV: call i1 @llvm.public.type.test(ptr {{.*}}, metadata !"_ZTSM4BaseFvvE.virtual")
  (b->*p)();
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM4BaseFvvE.virtual")
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTSM4BaseFvvE")
  // WPV: call i1 @llvm.public.type.test(ptr {{.*}}, metadata !"_ZTSM4BaseFvvE.virtual")
  (b->*pn)();
}

// CHECK-LABEL: define{{.*}} void @_Z10call_localv(
void call_local() {
  Local l;
  void (Local::*p)() = &Local::f;
  void (Local::*pn)() noexcept = &Local::f;
  // CHECK: memptr.virtual:
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata [[LOCAL_VID:![0-9]+]])
  // CHECK: memptr.nonvirtual:
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata [[LOCAL_ID:![0-9]+]])
  (l.*p)();
  // CHECK: memptr.virtual{{.*}}:
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata [[LOCAL_VID]])
  // CHECK: memptr.nonvirtual{{.*}}:
  // CHECK: call i1 @llvm.type.test(ptr {{.*}}, metadata [[LOCAL_ID]])
  (l.*pn)();
}

// CHECK-DAG: define{{.*}} void @_ZN1S1fEv({{.*}} !type [[S_F:![0-9]+]]
// CHECK-DAG: define{{.*}} void @_ZNK1S2fcEv({{.*}} !type [[S_FC:![0-9]+]]
// CHECK-DAG: define{{.*}} void @_ZNR1S2flEv({{.*}} !type [[S_FL:![0-9]+]]
// CHECK-DAG: define{{.*}} void @_ZNO1S2frEv({{.*}} !type [[S_FR:![0-9]+]]
// CHECK-DAG: define{{.*}} void @_ZN1S2fdEv({{.*}} !type [[S_F]]
// CHECK-DAG: define{{.*}} void @_ZN1S6fparamEPDoFvvE({{.*}} !type [[S_FPARAM:![0-9]+]]
// CHECK-DAG: define{{.*}} void @_ZN12_GLOBAL__N_15Local1fEv({{.*}} !type [[LOCAL_TYPE:![0-9]+]]
void S::f() noexcept {}
void S::fc() const noexcept {}
void S::fl() & noexcept {}
void S::fr() && noexcept {}
void S::fd() throw() {}
void S::fparam(void (*)() noexcept) noexcept {}
void Derived::v() noexcept {}
void Derived::vn() noexcept {}
void Local::f() noexcept {}

// CHECK-DAG: [[DERIVED_BASE_V]] = !{i64 16, !"_ZTSM4BaseFvvE.virtual"}
// CHECK-DAG: [[DERIVED_BASE_VN]] = !{i64 24, !"_ZTSM4BaseFvvE.virtual"}
// CHECK-DAG: [[DERIVED_V]] = !{i64 16, !"_ZTSM7DerivedFvvE.virtual"}
// CHECK-DAG: [[DERIVED_VN]] = !{i64 24, !"_ZTSM7DerivedFvvE.virtual"}
// CHECK-DAG: [[S_F]] = !{i64 0, !"_ZTSM1SFvvE"}
// CHECK-DAG: [[S_FC]] = !{i64 0, !"_ZTSM1SKFvvE"}
// CHECK-DAG: [[S_FL]] = !{i64 0, !"_ZTSM1SFvvRE"}
// CHECK-DAG: [[S_FR]] = !{i64 0, !"_ZTSM1SFvvOE"}
// CHECK-DAG: [[S_FPARAM]] = !{i64 0, !"_ZTSM1SFvPDoFvvEE"}
// CHECK-DAG: [[LOCAL_TYPE]] = !{i64 0, [[LOCAL_ID]]}
// CHECK-DAG: [[LOCAL_ID]] = distinct !{}

// WPV-DAG: [[WPV_DERIVED_BASE_V]] = !{i64 16, !"_ZTSM4BaseFvvE.virtual"}
// WPV-DAG: [[WPV_DERIVED_BASE_VN]] = !{i64 24, !"_ZTSM4BaseFvvE.virtual"}
// WPV-DAG: [[WPV_DERIVED_V]] = !{i64 16, !"_ZTSM7DerivedFvvE.virtual"}
// WPV-DAG: [[WPV_DERIVED_VN]] = !{i64 24, !"_ZTSM7DerivedFvvE.virtual"}
