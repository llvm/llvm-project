; RUN: not llc --check-canonical < %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=QUIET
; RUN: not llc --check-canonical=diff < %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DIFF

; QUIET-NOT: IR is not Canonical
; QUIET: error: '<stdin>': input IR is not canonical

; DIFF: Input IR is not Canonical. Instcombine Changes:
; DIFF: -  %sum = add i32 4, %x
; DIFF: +  %sum = add i32 %x, 4
; DIFF: error: '<stdin>': input IR is not canonical

define i32 @add4(i32 %x) {
entry:
  %sum = add i32 4, %x
  ret i32 %sum
}
