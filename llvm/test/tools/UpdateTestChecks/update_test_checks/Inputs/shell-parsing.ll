; RUN: opt -passes=instsimplify -S < %s 2> /dev/null | FileCheck %s --check-prefix="CHECK-QUOTED"
; RUN: opt -passes=instsimplify -S %s | FileCheck %s --check-prefix 'CHECK-SPACE'

define i32 @foo(i32 %x) {
  %y = add i32 %x, 0
  ret i32 %y
}
