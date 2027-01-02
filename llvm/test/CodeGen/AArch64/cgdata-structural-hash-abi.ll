; RUN: llc -enable-global-merge-func -disable-cgdata-for-merging -global-merging-skip-no-params=false -global-merging-param-overhead=0 < %s | FileCheck %s --implicit-check-not=".Tgm:"

target triple = "arm64-apple-darwin"

declare void @callee_int(i32)
declare void @callee_double(double)
declare fastcc void @callee_fast(i32)
declare void @callee_signext(i32 signext)
declare ptr @callee_ptr(ptr, i32)

; CHECK-LABEL: _integer_call_one.Tgm:
define void @integer_call_one() {
  call void @callee_int(i32 1)
  ret void
}

; CHECK-LABEL: _integer_call_two.Tgm:
define void @integer_call_two() {
  call void @callee_int(i32 2)
  ret void
}

; CHECK-LABEL: _unused_integer:
define void @unused_integer(i32 %unused) {
  call void @callee_int(i32 10)
  ret void
}

; CHECK-LABEL: _unused_double:
define void @unused_double(double %unused) {
  call void @callee_int(i32 20)
  ret void
}

; CHECK-LABEL: _tail_call:
define void @tail_call() {
  tail call void @callee_int(i32 4)
  ret void
}

; CHECK-LABEL: _optsize:
define void @optsize() optsize {
  call void @callee_int(i32 2)
  ret void
}

; CHECK-LABEL: _minsize.Tgm:
define void @minsize() minsize {
  call void @callee_int(i32 2)
  ret void
}

; CHECK-LABEL: _opt_minsize.Tgm:
define void @opt_minsize() optsize minsize {
  call void @callee_int(i32 2)
  ret void
}

; CHECK-LABEL: _store_i8.Tgm:
define void @store_i8(ptr %a) {
  store i8 0, ptr %a
  ret void
}

; CHECK-LABEL: _store_i8_two.Tgm:
define void @store_i8_two(ptr %a) {
  store i8 1, ptr %a
  ret void
}

; CHECK-LABEL: _store_i16:
define void @store_i16(ptr %a) {
  store i16 0, ptr %a
  ret void
}

; CHECK-LABEL: _double_call:
define void @double_call() {
  call void @callee_double(double 1.0)
  ret void
}

; CHECK-LABEL: _fast_call:
define void @fast_call() {
  call fastcc void @callee_fast(i32 3)
  ret void
}

; CHECK-LABEL: _signext_call:
define void @signext_call() {
  call void @callee_signext(i32 signext 5)
  ret void
}

; CHECK-LABEL: _ptr_call_one.Tgm:
define ptr @ptr_call_one(ptr %p) {
  %r = call ptr @callee_ptr(ptr %p, i32 6)
  ret ptr %r
}

; CHECK-LABEL: _ptr_call_two.Tgm:
define ptr @ptr_call_two(ptr %p) {
  %r = call ptr @callee_ptr(ptr %p, i32 7)
  ret ptr %r
}

; CHECK-LABEL: _returned_call:
define ptr @returned_call(ptr %p) {
  %r = call ptr @callee_ptr(ptr returned %p, i32 8)
  ret ptr %r
}

; Different byval array sizes are part of the function ABI, even when unused.
; CHECK-LABEL: _byval_small:
define void @byval_small(ptr byval([4 x i8]) %unused) {
  call void @callee_int(i32 11)
  ret void
}

; CHECK-LABEL: _byval_large:
define void @byval_large(ptr byval([8 x i8]) %unused) {
  call void @callee_int(i32 12)
  ret void
}
