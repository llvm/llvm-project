; RUN: mlir-translate -import-llvm -split-input-file %s | FileCheck %s

; CHECK: llvm.func private @[[F0:mlir\.llvm\.nameless_global_[0-9]+]]() -> i32
; CHECK: llvm.func private @[[F1:mlir\.llvm\.nameless_global_[0-9]+]]() -> i32
; CHECK: llvm.func @call_nameless
; CHECK: llvm.call @[[F0]]()
; CHECK: llvm.call @[[F1]]()

define private i32 @0() {
  ret i32 1
}

define private i32 @1() {
  ret i32 2
}

define i32 @call_nameless() {
  %1 = call i32 @0()
  %2 = call i32 @1()
  %3 = add i32 %1, %2
  ret i32 %3
}

; // -----

; CHECK-LABEL: llvm.mlir.global external constant @vtable
; CHECK: llvm.mlir.addressof @[[F:mlir\.llvm\.nameless_global_[0-9]+]] : !llvm.ptr
; CHECK: llvm.func private @[[F]]()

define private void @0() {
  ret void
}

@vtable = constant [2 x ptr] [ptr null, ptr @0]

; // -----

; CHECK-LABEL: llvm.mlir.global external constant @alias_ref
; CHECK: llvm.mlir.addressof @[[A:mlir\.llvm\.nameless_global_[0-9]+]] : !llvm.ptr
; CHECK: llvm.mlir.alias external @alias
; CHECK: llvm.mlir.addressof @[[F:mlir\.llvm\.nameless_global_[0-9]+]] : !llvm.ptr
; CHECK: llvm.mlir.alias external @[[A]]
; CHECK: llvm.mlir.addressof @[[F]] : !llvm.ptr
; CHECK: llvm.func private @[[F]]()

define private void @0() {
  ret void
}

@alias = alias void (), ptr @0
@1 = alias void (), ptr @0
@alias_ref = constant ptr @1

; // -----

; CHECK: llvm.mlir.ifunc external @[[I:mlir\.llvm\.nameless_global_[0-9]+]] : !llvm.func<void ()>, !llvm.ptr @[[R:mlir\.llvm\.nameless_global_[0-9]+]]
; CHECK: llvm.mlir.ifunc external @ifunc : !llvm.func<void ()>, !llvm.ptr @[[R]]
; CHECK: llvm.func private @[[R]]() -> !llvm.ptr
; CHECK: llvm.func @call_ifunc
; CHECK: llvm.call @[[I]]()

define private ptr @0() {
  ret ptr null
}

@ifunc = ifunc void (), ptr @0
@1 = ifunc void (), ptr @0

define void @call_ifunc() {
  call void @1()
  ret void
}

; // -----

; CHECK: llvm.mlir.global_ctors ctors = [@[[F:mlir\.llvm\.nameless_global_[0-9]+]]]
; CHECK: llvm.func private @[[F]]()

define private void @0() {
  ret void
}

@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 0, ptr @0, ptr null }]

; // -----

; CHECK-LABEL: llvm.mlir.global external constant @blockaddr
; CHECK: llvm.blockaddress <function = @[[F:mlir\.llvm\.nameless_global_[0-9]+]], tag = <id = 1>>
; CHECK: llvm.func private @[[F]]()

define private void @0() {
entry:
  br label %bb

bb:
  ret void
}

@blockaddr = constant ptr blockaddress(@0, %bb)

; // -----

; CHECK: llvm.func private @[[F:mlir\.llvm\.nameless_global_[0-9]+]](...) -> i32
; CHECK: llvm.func @personality_user() attributes {personality = @[[F]]}

define private i32 @0(...) {
  ret i32 0
}

define void @personality_user() personality ptr @0 {
  ret void
}

; // -----

; CHECK: llvm.func private @[[F:mlir\.llvm\.nameless_global_[0-9]+]]()
; CHECK: llvm.func @dso_local_equivalent_user
; CHECK: llvm.dso_local_equivalent @[[F]] : !llvm.ptr

define private void @0() {
  ret void
}

define ptr @dso_local_equivalent_user() {
  ret ptr dso_local_equivalent @0
}

; // -----

; CHECK: llvm.func private @[[F:mlir\.llvm\.nameless_global_[0-9]+]]()
; CHECK: llvm.func @callees_user()
; CHECK-SAME: #llvm.md_global_value<@[[F]]>

define private void @0() {
  ret void
}

define void @callees_user() !callees !0 {
  ret void
}

!0 = !{ptr @0}

; // -----

; CHECK: llvm.module_flags
; CHECK-SAME: #llvm.cgprofile_entry<from = @cg_profile_user, to = @[[F:mlir\.llvm\.nameless_global_[0-9]+]], count = 1>
; CHECK: llvm.func private @[[F]]()

define private void @0() {
  ret void
}

define void @cg_profile_user() {
  call void @0()
  ret void
}

!llvm.module.flags = !{!0}

!0 = !{i32 5, !"CG Profile", !1}
!1 = !{!2}
!2 = !{ptr @cg_profile_user, ptr @0, i64 1}
