; RUN: opt -passes="ipsccp<func-spec-only>" -force-specialization -S < %s | FileCheck %s
; RUN: opt -passes='function(require<domtree>),ipsccp<func-spec-only>,function(verify<domtree>)' -force-specialization -disable-output %s

; Check that invokes of @foo are redirected to its specializations.

declare i32 @__gxx_personality_v0(...)
declare void @sink(i32)

define internal i32 @foo(i1 %c) {
entry:
  br i1 %c, label %a, label %b
a:
  call void @sink(i32 1)
  ret i32 1
b:
  call void @sink(i32 2)
  ret i32 2
}

; CHECK-LABEL: define i32 @bar(
; CHECK:         invoke i32 @foo.specialized.{{[0-9]+}}(i1 true)
; CHECK:         invoke i32 @foo.specialized.{{[0-9]+}}(i1 false)
define i32 @bar() personality ptr @__gxx_personality_v0 {
entry:
  %r1 = invoke i32 @foo(i1 true) to label %cont1 unwind label %lpad
cont1:
  %r2 = invoke i32 @foo(i1 false) to label %cont2 unwind label %lpad
cont2:
  %s = add i32 %r1, %r2
  ret i32 %s
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}
