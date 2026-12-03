; Import GUIDs follow successful inlines. Both deleted and retained callees
; keep their hints available, without adding entry counts or duplicating GUIDs.
;
; RUN: opt -passes=always-inline -S %s -o %t.ll
; RUN: FileCheck %s --check-prefix=ON --implicit-check-not=sample.pending.imports < %t.ll
; RUN: opt -passes=always-inline -sample-profile-preserve-import-hints=true -S %s -o %t.on.ll
; RUN: diff %t.ll %t.on.ll
; RUN: opt -passes=always-inline -sample-profile-preserve-import-hints=false -S %s -o - | FileCheck %s --check-prefix=OFF
; Persistent MD_prof import lists survive ordinary and summary-producing writers.
; RUN: opt %t.ll -o %t.plain.bc
; RUN: llvm-dis %t.plain.bc -o - | FileCheck %s --check-prefix=ON
; RUN: opt -module-summary %t.ll -o %t.bc
; RUN: llvm-dis %t.bc -o %t.summary.ll
; RUN: FileCheck %s --check-prefix=ON --implicit-check-not=sample.pending.imports < %t.summary.ll
; RUN: FileCheck %s --check-prefix=SUMMARY < %t.summary.ll
; RUN: opt -passes=always-inline -thinlto-bc %s -o %t.thin.bc
; RUN: llvm-dis %t.thin.bc -o %t.thin.ll
; RUN: FileCheck %s --check-prefix=ON --implicit-check-not=sample.pending.imports < %t.thin.ll
; RUN: FileCheck %s --check-prefix=SUMMARY < %t.thin.ll
;
; A starts with its own hints, including overlap with R and a high-bit GUID.
; Repeated R calls and overlap with H must not duplicate targets.
; ON-LABEL: define void @A()
; ON-SAME: !prof ![[A:[0-9]+]]
; ON-LABEL: define void @B()
; ON-SAME: !prof ![[B:[0-9]+]]
; ON-NOT: define internal void @R
; ON-NOT: define internal void @leaf
; H survives. It retains its own hint and the hint inherited from leaf.
; ON-LABEL: define void @H()
; ON-SAME: !prof ![[H:[0-9]+]]
; ON-LABEL: define void @other_caller(){{( !guid ![0-9]+)?}} {
; ON-NEXT: call void @H() #{{[0-9]+}}
; ON-LABEL: define void @unknown_count()
; ON-SAME: !prof ![[UNKNOWN:[0-9]+]]
; ON-LABEL: define void @absent_count()
; ON-SAME: !prof ![[ABSENT:[0-9]+]]
; Neither an absent nor a count-only callee profile creates caller metadata.
; ON-LABEL: define void @unprofiled_caller(){{( !guid ![0-9]+)?}} {
; ON-NEXT: ret void
; A noinline call must not transfer the callee's hints.
; ON-LABEL: define void @not_inlined()
; ON-SAME: !prof ![[NOINLINE:[0-9]+]]
; ON: call void @keep()
; ON-LABEL: define void @keep()
; ON-SAME: !prof ![[KEEP:[0-9]+]]
; Outer is visited before inner. The cloned inner call must still carry hints.
; ON-LABEL: define void @outer()
; ON-SAME: !prof ![[OUTER:[0-9]+]]
; ON-LABEL: define void @outer_first()
; ON-SAME: !prof ![[OUTERFIRST:[0-9]+]]
; ON: ![[A]] = !{!"function_entry_count", i64 7777, i64 100, i64 101, i64 102, i64 103, i64 -7}
; ON: ![[B]] = !{!"function_entry_count", i64 0, i64 101, i64 102, i64 103}
; ON: ![[H]] = !{!"function_entry_count", i64 {{[0-9]+}}, i64 101, i64 102, i64 103}
; ON: ![[UNKNOWN]] = !{!"function_entry_count", i64 -1, i64 101, i64 104}
; ON: ![[ABSENT]] = !{!"function_entry_count", i64 -1, i64 101}
; ON: ![[NOINLINE]] = !{!"function_entry_count", i64 5, i64 106}
; ON: ![[KEEP]] = !{!"function_entry_count", i64 99, i64 105}
; ON: ![[OUTER]] = !{!"function_entry_count", i64 {{[0-9]+}}, i64 201, i64 202}
; ON: ![[OUTERFIRST]] = !{!"function_entry_count", i64 4321, i64 201, i64 202}
;
; OFF-LABEL: define void @A()
; OFF-SAME: !prof ![[A:[0-9]+]]
; OFF-LABEL: define void @B()
; OFF-SAME: !prof ![[B:[0-9]+]]
; OFF-LABEL: define void @H()
; OFF-SAME: !prof ![[H:[0-9]+]]
; OFF-LABEL: define void @unknown_count()
; OFF-SAME: !prof ![[UNKNOWN:[0-9]+]]
; OFF-LABEL: define void @absent_count() {
; OFF: ![[A]] = !{!"function_entry_count", i64 7777, i64 100, i64 101, i64 -7}
; OFF: ![[B]] = !{!"function_entry_count", i64 0}
; OFF: ![[H]] = !{!"function_entry_count", i64 {{[0-9]+}}, i64 101, i64 102}
; OFF: ![[UNKNOWN]] = !{!"function_entry_count", i64 -1, i64 104}
;
; SUMMARY-DAG: ^[[EXT:[0-9]+]] = gv: (guid: 101)
; SUMMARY-DAG: ^[[HEXT:[0-9]+]] = gv: (guid: 102)
; SUMMARY-DAG: ^[[LEAFEXT:[0-9]+]] = gv: (guid: 103)
; SUMMARY-DAG: name: "B", {{.*}}calls: ((callee: ^[[HEXT]], hotness: critical), (callee: ^[[LEAFEXT]], hotness: critical), (callee: ^[[EXT]], hotness: critical))
; SUMMARY-DAG: name: "H", {{.*}}calls: ((callee: ^[[HEXT]], hotness: critical), (callee: ^[[LEAFEXT]], hotness: critical), (callee: ^[[EXT]], hotness: critical))

source_filename = "imports.c"

define void @A() !prof !9 {
  call void @R()
  call void @R()
  call void @H()
  call void @unprofiled()
  call void @count_only()
  ret void
}

define void @B() !prof !10 {
  call void @R()
  call void @H()
  ret void
}

define internal void @R() alwaysinline !guid !0 !prof !3 {
  ret void
}

; Inner-first order: leaf is visited before H.
define internal void @leaf() alwaysinline !guid !2 !prof !5 {
  ret void
}

define void @H() alwaysinline !guid !1 !prof !4 {
  call void @leaf()
  ret void
}

; This call is not inlined, so H's original hints are still needed here.
define void @other_caller() {
  call void @H() noinline
  ret void
}

define void @unknown_count() !prof !11 {
  call void @R()
  ret void
}

define void @absent_count() {
  call void @R()
  ret void
}

define void @unprofiled_caller() {
  call void @unprofiled()
  call void @count_only()
  ret void
}

define internal void @unprofiled() alwaysinline {
  ret void
}

define internal void @count_only() alwaysinline !prof !12 {
  ret void
}

define void @not_inlined() !prof !13 {
  call void @keep()
  ret void
}

define void @keep() noinline !prof !14 {
  ret void
}

; Outer-first order: outer is visited before inner.
define void @outer() alwaysinline !prof !15 {
  call void @inner()
  ret void
}

define internal void @inner() alwaysinline !prof !16 {
  ret void
}

define void @outer_first() !prof !17 {
  call void @outer()
  ret void
}

!0 = !{i64 1}
!1 = !{i64 2}
!2 = !{i64 3}
!3 = !{!"function_entry_count", i64 999, i64 101}
!4 = !{!"function_entry_count", i64 321, i64 101, i64 102}
!5 = !{!"function_entry_count", i64 123, i64 103}
!9 = !{!"function_entry_count", i64 7777, i64 100, i64 101, i64 -7}
!10 = !{!"function_entry_count", i64 0}
!11 = !{!"function_entry_count", i64 -1, i64 104}
!12 = !{!"function_entry_count", i64 654}
!13 = !{!"function_entry_count", i64 5, i64 106}
!14 = !{!"function_entry_count", i64 99, i64 105}
!15 = !{!"function_entry_count", i64 33, i64 201}
!16 = !{!"function_entry_count", i64 44, i64 202}
!17 = !{!"function_entry_count", i64 4321}
