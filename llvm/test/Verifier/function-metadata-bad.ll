; RUN: not llvm-as < %s -disable-output 2>&1 | FileCheck %s

define i32 @bad1() !prof !0 {
  ret i32 0
}

!0 = !{i32 123, i32 3}
; CHECK: assembly parsed, but does not verify as correct!
; CHECK-NEXT: expected string with name of the !prof annotation
; CHECK-NEXT: !{{[0-9]+}} = !{i32 123, i32 3}

define i32 @bad2() !prof !1 {
  ret i32 0
}

!1 = !{!"function_entry_count"}
; CHECK-NEXT: !prof annotations should have no less than 2 operands
; CHECK-NEXT: !{{[0-9]+}} = !{!"function_entry_count"}


define i32 @bad3() !prof !2 {
  ret i32 0
}

!2 = !{!"some_other_count", i64 200}
; CHECK-NEXT: first operand should be 'function_entry_count'
; CHECK-NEXT: !{{[0-9]+}} = !{!"some_other_count", i64 200}

define i32 @bad4() !prof !3 {
  ret i32 0
}

!3 = !{!"function_entry_count", !"string"}
; CHECK-NEXT: expected integer argument to function_entry_count
; CHECK-NEXT: !{{[0-9]+}} = !{!"function_entry_count", !"string"}

define i32 @bad5() !prof !4 {
  ret i32 0
}

!4 = !{!"function_entry_count", i64 100, i64 1, !"some_other_string", i64 2, i64 3}
; CHECK-NEXT: expected 'sample_profile_guid' or 'inline_context_roots' string in function_entry_count
; CHECK-NEXT: !{{[0-9]+}} = !{!"function_entry_count", i64 100, i64 1, !"some_other_string", i64 2, i64 3}

define i32 @bad6() !prof !5 {
  ret i32 0
}

!5 = !{!"function_entry_count", i64 100, !"inline_context_roots", i64 2, i64 3, !"inline_context_roots"}
; CHECK-NEXT: expected at most one 'inline_context_roots' string in function_entry_count
; CHECK-NEXT: !{{[0-9]+}} = !{!"function_entry_count", i64 100, !"inline_context_roots", i64 2, i64 3, !"inline_context_roots"}

define i32 @bad7() !prof !6 {
  ret i32 0
}

!6 = !{!"function_entry_count", i64 100, !"inline_context_roots", i64 2, i64 3, i64 4}
; CHECK-NEXT: expected (inlinee, root) GUID pairs after 'inline_context_roots'
; CHECK-NEXT: !{{[0-9]+}} = !{!"function_entry_count", i64 100, !"inline_context_roots", i64 2, i64 3, i64 4}

define i32 @bad8() !prof !7 {
  ret i32 0
}

!7 = !{!"function_entry_count", i64 100, !"sample_profile_guid", i64 2, i64 3}
; CHECK-NEXT: expected one GUID after 'sample_profile_guid'
; CHECK-NEXT: !{{[0-9]+}} = !{!"function_entry_count", i64 100, !"sample_profile_guid", i64 2, i64 3}
