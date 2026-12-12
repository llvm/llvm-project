// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux -fsymbol-partition=foo -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux -fsymbol-partition=foo -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux -fsymbol-partition=foo -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM

struct S {
  virtual void f();
};

void S::f() {}

int gv;
extern int ext;
int use() { return ext; }

extern "C" void *f() { return 0; }

void decl();
void call() { decl(); }

// CIR-DAG: cir.global external @gv = #cir.int<0> : !s32i align(4) partition("foo")
// CIR-DAG: cir.global "private" external @ext : !s32i align(4) partition("foo")
// CIR-DAG: cir.global constant external @_ZTV1S = {{.*}} align(8) partition("foo")
// CIR-DAG: cir.global constant external @_ZTS1S = {{.*}} align(1) partition("foo")
// CIR-DAG: cir.global constant external @_ZTI1S = {{.*}} align(8) partition("foo")
// CIR-DAG: cir.func {{.*}}@_ZN1S1fEv({{.*}}) attributes {{{.*}}partition = "foo"}
// CIR-DAG: cir.func {{.*}}@f() -> !cir.ptr<!void> attributes {{{.*}}partition = "foo"}
// CIR-DAG: cir.func {{.*}}@_Z3usev() -> (!s32i {llvm.noundef}) attributes {{{.*}}partition = "foo"}
// CIR-DAG: cir.func {{.*}}@_Z4callv() attributes {{{.*}}partition = "foo"}
// CIR-DAG: cir.func private @_Z4declv() attributes {{{.*}}partition = "foo"}

// LLVM-DAG: @gv = global i32 0, partition "foo", align 4
// LLVM-DAG: @ext = external global i32, partition "foo", align 4
// LLVM-DAG: @_ZTV1S = constant { [3 x ptr] } { [3 x ptr] [ptr null, ptr @_ZTI1S, ptr @_ZN1S1fEv] }, partition "foo", align 8
// LLVM-DAG: @_ZTS1S = constant [3 x i8] c"1S\00", partition "foo", align 1
// LLVM-DAG: @_ZTI1S = constant { ptr, ptr } { ptr getelementptr inbounds {{(nuw )?}}(i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i64 16), ptr @_ZTS1S }, partition "foo", align 8
// LLVM-DAG: define dso_local void @_ZN1S1fEv(ptr noundef nonnull align 8 dereferenceable(8) %{{.*}}) unnamed_addr #{{.*}} partition "foo" align 2 {
// LLVM-DAG: define dso_local ptr @f() #{{.*}} partition "foo" {
// LLVM-DAG: define dso_local noundef i32 @_Z3usev() #{{.*}} partition "foo" {
// LLVM-DAG: define dso_local void @_Z4callv() #{{.*}} partition "foo" {
// LLVM-DAG: declare void @_Z4declv() #{{.*}} partition "foo"
