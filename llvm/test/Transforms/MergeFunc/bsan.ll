; RUN: opt -passes=mergefunc -S < %s -o %t
; RUN: FileCheck %s --check-prefix=POST-BSAN < %t
; RUN: FileCheck %s --check-prefix=PLAIN < %t
; RUN: FileCheck %s --check-prefix=PRE-BSAN < %t

declare void @__bsan_validate_params(ptr, i64, i64)
declare void @other_fn(ptr, i64, i64)

; Functions referenced by __bsan_validate_params must not be merged, even when
; their bodies are identical.
; POST-BSAN-LABEL: define dso_local i32 @post_bsan_a(
; POST-BSAN-NEXT: %sum = add i32 %x, %y
; POST-BSAN-NEXT: %mul = mul i32 %sum, %x
; POST-BSAN-NEXT: %sub = sub i32 %mul, %y
; POST-BSAN-NEXT: ret i32 %sub
define dso_local i32 @post_bsan_a(i32 %x, i32 %y) {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; POST-BSAN-LABEL: define dso_local i32 @post_bsan_b(
; POST-BSAN-NEXT: %sum = add i32 %x, %y
; POST-BSAN-NEXT: %mul = mul i32 %sum, %x
; POST-BSAN-NEXT: %sub = sub i32 %mul, %y
; POST-BSAN-NEXT: ret i32 %sub
define dso_local i32 @post_bsan_b(i32 %x, i32 %y) {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; Control pair: identical functions referenced by an unrelated call are merged.
; PLAIN-LABEL: define dso_local i32 @plain_a(
; PLAIN-NEXT: %sum = add i32 %x, %y
define dso_local i32 @plain_a(i32 %x, i32 %y) {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  %res = add i32 %sub, 7
  ret i32 %res
}

; PLAIN-LABEL: define dso_local i32 @plain_b(
; PLAIN-NEXT: tail call i32 @plain_a(
define dso_local i32 @plain_b(i32 %x, i32 %y) {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  %res = add i32 %sub, 7
  ret i32 %res
}

define void @refs() {
  call void @__bsan_validate_params(ptr @post_bsan_a, i64 1, i64 0)
  call void @__bsan_validate_params(ptr @post_bsan_b, i64 1, i64 0)
  call void @other_fn(ptr @plain_a, i64 1, i64 0)
  call void @other_fn(ptr @plain_b, i64 1, i64 0)
  ret void
}

; Pre-BSan functions with sanitize_borrow may be merged via a forwarding thunk;
; verify the generated thunk preserves sanitize_borrow.
; PRE-BSAN-LABEL: define dso_local i32 @pre_bsan_a(
; PRE-BSAN-SAME: ) [[BSAN_ATTR:#[0-9]+]] {
define dso_local i32 @pre_bsan_a(i32 %x, i32 %y) sanitize_borrow {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  %res = xor i32 %sub, 42
  ret i32 %res
}

; PRE-BSAN-LABEL: define dso_local i32 @pre_bsan_b(
; PRE-BSAN-SAME: ) [[BSAN_ATTR]] {
; PRE-BSAN-NEXT: tail call i32 @pre_bsan_a(
define dso_local i32 @pre_bsan_b(i32 %x, i32 %y) sanitize_borrow {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  %res = xor i32 %sub, 42
  ret i32 %res
}

; PRE-BSAN: attributes [[BSAN_ATTR]] = { sanitize_borrow }
