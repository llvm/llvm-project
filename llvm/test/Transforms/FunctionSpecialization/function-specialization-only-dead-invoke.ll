; RUN: opt -passes="ipsccp<func-spec-only>" -force-specialization -S < %s | FileCheck %s
; RUN: opt -passes='function(require<domtree>),ipsccp<func-spec-only>,function(verify<domtree>)' -force-specialization -disable-output %s

; @foo is fully specialized and removed. The invoke of it in the dead block of
; @bar must go with it, leaving @bar valid.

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
; CHECK-NOT:     invoke
; CHECK-NOT:     landingpad
; CHECK:         ret i32
define i32 @bar() personality ptr @__gxx_personality_v0 {
entry:
  %r1 = call i32 @foo(i1 true)
  %r2 = call i32 @foo(i1 false)
  br i1 false, label %dead, label %exit
dead:
  %x = invoke i32 @foo(i1 true) to label %cont unwind label %lpad
cont:
  br label %exit
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
exit:
  %s = add i32 %r1, %r2
  ret i32 %s
}

; CHECK-LABEL: define i32 @baz(
; CHECK:         ret i32 4
define i32 @baz() {
  %t = add i32 1, 2
  %r = call i32 @foo(i1 true)
  %s = add i32 %r, %t
  ret i32 %s
}
