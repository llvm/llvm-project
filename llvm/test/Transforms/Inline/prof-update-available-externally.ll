; RUN: opt < %s -passes='require<profile-summary>,cgscc(inline)' -S | FileCheck %s --check-prefixes=COMMON,CHECK
; RUN: opt < %s -passes='require<profile-summary>,cgscc(inline)' -inline-disable-keep-callee-count-for-avail-extern-callers -S | FileCheck %s --check-prefixes=COMMON,DISABLED
; Checks that inlining into an available_externally caller scales the cloned
; callsite VP metadata without decrementing the callee's entry count or VP
; metadata, and that -inline-disable-keep-callee-count-for-avail-extern-callers
; restores the decrementing behavior.

@func = global ptr null

; COMMON: define void @callee() !prof ![[ENTRY_COUNT:[0-9]+]]
define void @callee() !prof !15 {
  %f = load ptr, ptr @func
; COMMON: call void %f(), !prof ![[COUNT_IND_CALLEE:[0-9]+]]
  call void %f(), !prof !18
  ret void
}

; COMMON: define available_externally void @caller()
define available_externally void @caller() !prof !21 {
; COMMON: call void %f.i(), !prof ![[COUNT_IND_CALLER:[0-9]+]]
  call void @callee()
  ret void
}

!15 = !{!"function_entry_count", i64 1000}
!18 = !{!"VP", i32 0, i64 140, i64 111, i64 80, i64 222, i64 40, i64 333, i64 20}
!21 = !{!"function_entry_count", i64 400}

; CHECK: ![[ENTRY_COUNT]] = !{!"function_entry_count", i64 1000}
; CHECK: ![[COUNT_IND_CALLEE]] = !{!"VP", i32 0, i64 140, i64 111, i64 80, i64 222, i64 40, i64 333, i64 20}
; DISABLED: ![[ENTRY_COUNT]] = !{!"function_entry_count", i64 600}
; DISABLED: ![[COUNT_IND_CALLEE]] = !{!"VP", i32 0, i64 84, i64 111, i64 48, i64 222, i64 24, i64 333, i64 12}
; COMMON: ![[COUNT_IND_CALLER]] = !{!"VP", i32 0, i64 56, i64 111, i64 32, i64 222, i64 16, i64 333, i64 8}
