; RUN: split-file %s %t
; RUN: not llvm-diff %t/a.ll %t/b.ll 2>&1 | FileCheck %s

; Check that swapped operands from the same block are reported as a difference.

; CHECK:      in function func:
; CHECK-NEXT:   in block %entry:
; CHECK-NEXT:     >   %sub = sub i32 %y, %x
; CHECK-NEXT:     >   ret i32 %sub
; CHECK-NEXT:     <   %sub = sub i32 %x, %y
; CHECK-NEXT:     <   ret i32 %sub
; CHECK-NOT:  {{.}}

;--- a.ll
define i32 @func(i32 %a, i32 %b) {
entry:
  %x = add i32 %a, 1
  %y = add i32 %b, 2
  %sub = sub i32 %x, %y
  ret i32 %sub
}

;--- b.ll
define i32 @func(i32 %a, i32 %b) {
entry:
  %x = add i32 %a, 1
  %y = add i32 %b, 2
  %sub = sub i32 %y, %x
  ret i32 %sub
}
