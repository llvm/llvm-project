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
