; A module can request the import of a function by listing its GUID in the
; function_entry_count metadata of one of its functions, which turns the call
; edge into a critical one. The callees of the requested function are subject
; to the usual, decaying threshold, unless -import-critical-callees is given.

; RUN: opt -module-summary %s -o %t.main.bc
; RUN: opt -module-summary %p/Inputs/critical-callees.ll -o %t.inputs.bc
; RUN: llvm-lto -thinlto -o %t.summary %t.main.bc %t.inputs.bc

; Every function of the input has 5 instructions, apart from @large. That is
; within the threshold of the critical edge to @requested and of the edge to
; @plain1, and above the threshold for the functions those call.
; RUN: opt -passes=function-import -summary-file %t.summary.thinlto.bc %t.main.bc \
; RUN:   -import-instr-limit=5 -S | FileCheck %s --check-prefixes=CHECK,DEFAULT

; With the option, the callees of @requested are imported like @requested.
; The callee of @plain1, which was not requested, still is not.
; RUN: opt -passes=function-import -summary-file %t.summary.thinlto.bc %t.main.bc \
; RUN:   -import-instr-limit=5 -import-critical-callees -S \
; RUN:   | FileCheck %s --check-prefixes=CHECK,CALLEES,LARGE

; The threshold of the critical edge applies to the callees as well.
; RUN: opt -passes=function-import -summary-file %t.summary.thinlto.bc %t.main.bc \
; RUN:   -import-instr-limit=5 -import-critical-callees \
; RUN:   -import-critical-multiplier=1 -S \
; RUN:   | FileCheck %s --check-prefixes=CHECK,CALLEES,NOLARGE

define void @anchor() !prof !0 {
entry:
  ret void
}

define void @main() {
entry:
  call void @plain1()
  ret void
}

declare void @plain1()

; CHECK-DAG: define available_externally void @requested()
; CHECK-DAG: define available_externally void @plain1()
; CHECK-DAG: declare void @plain2()

; DEFAULT-DAG: declare void @callee1()
; DEFAULT-NOT: @callee2
; DEFAULT-NOT: @large

; CALLEES-DAG: define available_externally void @callee1()
; CALLEES-DAG: define available_externally void @callee2()
; LARGE-DAG: define available_externally void @large()
; NOLARGE-DAG: declare void @large()

; 3652450896430408039 is the GUID of requested.
!0 = !{!"function_entry_count", i64 1, i64 3652450896430408039}
