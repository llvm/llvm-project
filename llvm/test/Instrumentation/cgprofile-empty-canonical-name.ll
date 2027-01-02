; RUN: opt < %s -passes='cg-profile' -S | FileCheck %s

; A function whose entire name is a strippable suffix (e.g. ".llvm.123")
; canonicalizes to an empty name.

; CHECK: define void @.llvm.123()
define void @.llvm.123() {
  ret void
}

; The symtab is only built for indirect calls with value profile data.
define void @caller(ptr %fp) !prof !0 {
  call void %fp(), !prof !1
  ret void
}

; CHECK: !{ptr @caller, ptr @.llvm.123, i64 10}

!0 = !{!"function_entry_count", i64 10}
; MD5(".llvm.123")
!1 = !{!"VP", i32 0, i64 10, i64 -7137052288666232996, i64 10}
