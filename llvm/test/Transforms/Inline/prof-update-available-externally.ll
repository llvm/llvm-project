; RUN: opt < %s -passes='require<profile-summary>,cgscc(inline)' -S | FileCheck %s
; Checks that inlining into an available_externally caller scales the cloned
; callsite VP metadata without decrementing the callee's entry count or VP
; metadata.

@func = global ptr null

; CHECK: define void @callee() !prof ![[ENTRY_COUNT:[0-9]+]]
define void @callee() !prof !15 {
  %f = load ptr, ptr @func
; CHECK: call void %f(), !prof ![[COUNT_IND_CALLEE:[0-9]+]]
  call void %f(), !prof !18
  ret void
}

; CHECK: define available_externally void @caller()
define available_externally void @caller() !prof !21 {
; CHECK: call void %f.i(), !prof ![[COUNT_IND_CALLER:[0-9]+]]
  call void @callee()
  ret void
}

!15 = !{!"function_entry_count", i64 1000}
!18 = !{!"VP", i32 0, i64 140, i64 111, i64 80, i64 222, i64 40, i64 333, i64 20}
!21 = !{!"function_entry_count", i64 400}

; CHECK: ![[ENTRY_COUNT]] = !{!"function_entry_count", i64 1000}
; CHECK: ![[COUNT_IND_CALLEE]] = !{!"VP", i32 0, i64 140, i64 111, i64 80, i64 222, i64 40, i64 333, i64 20}
; CHECK: ![[COUNT_IND_CALLER]] = !{!"VP", i32 0, i64 56, i64 111, i64 32, i64 222, i64 16, i64 333, i64 8}
