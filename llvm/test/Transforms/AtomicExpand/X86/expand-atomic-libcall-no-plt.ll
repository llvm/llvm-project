; RUN: opt -mtriple=x86_64-linux-gnu -passes='require<libcall-lowering-info>,atomic-expand' -S < %s | FileCheck %s

; The inserted atomic libcall is nonlazybind with RtLibUseGOT.

define i128 @load(ptr %p) {
; CHECK-LABEL: define i128 @load(
; CHECK: call i128 @__atomic_load_16(ptr captures(none) %p, i32 5) [[ATTRS:#[0-9]+]]
  %v = load atomic i128, ptr %p seq_cst, align 16
  ret i128 %v
}

; CHECK: declare i128 @__atomic_load_16(ptr captures(none), i32) [[ATTRS]]
; CHECK: attributes [[ATTRS]] = { nocallback nofree nounwind nonlazybind willreturn }

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"RtLibUseGOT", i32 1}
