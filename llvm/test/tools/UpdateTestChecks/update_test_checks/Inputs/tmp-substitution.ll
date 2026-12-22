; RUN: opt -passes=instsimplify -S < %s 2> %t.err | FileCheck %s --check-prefix=FIRST
; RUN: cat %t.err %s | opt -passes=instsimplify -S | FileCheck %s --check-prefix=SECOND

define i32 @foo(i32 %x) {
  %y = add i32 %x, 0
  ret i32 %y
}
