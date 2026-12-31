; RUN: opt -mtriple=x86_64-linux-gnu -passes='require<libcall-lowering-info>,dwarf-eh-prepare' -S < %s | FileCheck %s

; The inserted rewind function declaration is nonlazybind with RtLibUseGOT.

declare void @might_throw()
declare i32 @__gxx_personality_v0(...)

define void @foo() personality ptr @__gxx_personality_v0 {
  invoke void @might_throw()
          to label %cont unwind label %lpad

cont:
  ret void

lpad:
  %ehvals = landingpad { ptr, i32 }
      cleanup
  resume { ptr, i32 } %ehvals
}

; CHECK: call void @_Unwind_Resume(ptr
; CHECK: declare void @_Unwind_Resume(ptr) [[ATTRS:#[0-9]+]]
; CHECK: attributes [[ATTRS]] = { noreturn nonlazybind }

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"RtLibUseGOT", i32 1}
