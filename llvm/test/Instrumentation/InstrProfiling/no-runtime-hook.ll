; Check that -instrprof-runtime-hook=false drops the reference to the profile
; runtime, but not the instrumentation.

; Including some triples that take different approaches to the hook/user:
; RUN: opt < %s -mtriple=arm64-apple-macosx -passes=instrprof -instrprof-runtime-hook=false -S | FileCheck %s --implicit-check-not=__llvm_profile_runtime
; RUN: opt < %s -mtriple=x86_64-pc-windows-msvc -passes=instrprof -instrprof-runtime-hook=false -S | FileCheck %s --implicit-check-not=__llvm_profile_runtime
; RUN: opt < %s -mtriple=x86_64-unknown-linux-gnu -passes=instrprof -instrprof-runtime-hook=false -S | FileCheck %s --implicit-check-not=__llvm_profile_runtime

; CHECK: @__profc_foo =
; CHECK: @__profd_foo =
; CHECK: define void @foo()
; CHECK: store i64 {{.*}} @__profc_foo

@__profn_foo = private constant [3 x i8] c"foo"

define void @foo() {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 0, i32 1, i32 0)
  ret void
}

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)
