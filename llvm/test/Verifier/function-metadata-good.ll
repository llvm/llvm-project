; RUN: llvm-as < %s -disable-output 2>&1

; Function foo() is called 2,304 times at runtime.
define i32 @foo() !prof !0 {
  ret i32 0
}

!0 = !{!"function_entry_count", i32 2304}

; Function bar() imports GUID 1, and is inlined into GUIDs 3 and 4 in the
; sample profile.
define i32 @bar() !prof !1 {
  ret i32 0
}

!1 = !{!"function_entry_count", i64 -1, i64 1, !"inline_context_roots", i64 2, i64 3, i64 2, i64 4}

; Function baz() is matched to the profile of GUID 5.
define i32 @baz() !prof !2 {
  ret i32 0
}

!2 = !{!"function_entry_count", i64 -1, !"sample_profile_guid", i64 5, !"inline_context_roots", i64 5, i64 3}
