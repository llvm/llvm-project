; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-linux-gnu < %s | FileCheck %s

; Inserted declarations are nonlazybind with RtLibUseGOT. An existing
; declaration is not modified.

declare void @__stack_chk_fail()

; CHECK: declare void @__stack_chk_fail(){{$}}
; CHECK: declare void @_Unwind_Resume(ptr) [[ATTRS:#[0-9]+]]
; CHECK: attributes [[ATTRS]] = { noreturn nonlazybind }

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"RtLibUseGOT", i32 1}
