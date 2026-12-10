; RUN: opt -passes="ipsccp<func-spec-only>" -force-specialization -S < %s | FileCheck %s --check-prefix=ALONE
; RUN: opt -passes="ipsccp<no-func-spec>,ipsccp<func-spec-only>" -force-specialization -S < %s | FileCheck %s --check-prefix=AFTER

; func-spec-only does not build PredicateInfo, so it does not see that %x is 3
; in %t. After a full IPSCCP has folded that, it specializes @f on it.

declare void @sink(i32)

define internal i32 @f(i32 %a) {
  %c = icmp eq i32 %a, 7
  br i1 %c, label %t, label %e
t:
  call void @sink(i32 1)
  ret i32 1
e:
  call void @sink(i32 2)
  ret i32 2
}

; ALONE-NOT: specialized
; AFTER:     call i32 @f.specialized.{{[0-9]+}}(i32 3)
define i32 @g(i32 %x, i32 %y) {
  %c = icmp eq i32 %x, 3
  br i1 %c, label %t, label %e
t:
  %r = call i32 @f(i32 %x)
  ret i32 %r
e:
  %r2 = call i32 @f(i32 %y)
  ret i32 %r2
}
