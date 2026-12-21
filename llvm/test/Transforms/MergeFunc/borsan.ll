; RUN: opt -passes=mergefunc -S < %s -o %t
; RUN: FileCheck %s --check-prefix=POST-BORSAN < %t
; RUN: FileCheck %s --check-prefix=PLAIN < %t
; RUN: FileCheck %s --check-prefix=PRE-BORSAN < %t

declare void @__borsan_validate_params(ptr, i64, i64)
declare void @other_fn(ptr, i64, i64)

; Functions referenced by __borsan_validate_params must not be merged, even when
; their bodies are identical.
; POST-BORSAN-LABEL: define dso_local i32 @post_borsan_a(
; POST-BORSAN-NEXT: %sum = add i32 %x, %y
; POST-BORSAN-NEXT: %mul = mul i32 %sum, %x
; POST-BORSAN-NEXT: %sub = sub i32 %mul, %y
; POST-BORSAN-NEXT: ret i32 %sub
define dso_local i32 @post_borsan_a(i32 %x, i32 %y) {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; POST-BORSAN-LABEL: define dso_local i32 @post_borsan_b(
; POST-BORSAN-NEXT: %sum = add i32 %x, %y
; POST-BORSAN-NEXT: %mul = mul i32 %sum, %x
; POST-BORSAN-NEXT: %sub = sub i32 %mul, %y
; POST-BORSAN-NEXT: ret i32 %sub
define dso_local i32 @post_borsan_b(i32 %x, i32 %y) {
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
  call void @__borsan_validate_params(ptr @post_borsan_a, i64 1, i64 0)
  call void @__borsan_validate_params(ptr @post_borsan_b, i64 1, i64 0)
  call void @other_fn(ptr @plain_a, i64 1, i64 0)
  call void @other_fn(ptr @plain_b, i64 1, i64 0)
  ret void
}

; Pre-BorSan functions with sanitize_borrow may be merged via a forwarding thunk;
; verify the generated thunk preserves sanitize_borrow.
; PRE-BORSAN-LABEL: define dso_local i32 @pre_borsan_a(
; PRE-BORSAN-SAME: ) [[BORSAN_ATTR:#[0-9]+]] {
define dso_local i32 @pre_borsan_a(i32 %x, i32 %y) sanitize_borrow {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  %res = xor i32 %sub, 42
  ret i32 %res
}

; PRE-BORSAN-LABEL: define dso_local i32 @pre_borsan_b(
; PRE-BORSAN-SAME: ) [[BORSAN_ATTR]] {
; PRE-BORSAN-NEXT: tail call i32 @pre_borsan_a(
define dso_local i32 @pre_borsan_b(i32 %x, i32 %y) sanitize_borrow {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  %res = xor i32 %sub, 42
  ret i32 %res
}

; PRE-BORSAN: attributes [[BORSAN_ATTR]] = { sanitize_borrow }
