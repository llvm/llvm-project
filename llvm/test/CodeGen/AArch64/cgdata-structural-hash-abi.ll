; RUN: llc -enable-global-merge-func -disable-cgdata-for-merging -global-merging-skip-no-params=false -global-merging-param-overhead=0 < %s | FileCheck %s --implicit-check-not=".Tgm:"

target triple = "arm64-apple-darwin"

declare void @callee_int(i32)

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
