; RUN: llc -mtriple=thumbv7-windows -mcpu=cortex-a9 -o - %s | FileCheck %s
; RUN: llc -mtriple=thumbv7-unknown-uefi -mcpu=cortex-a9 -o - %s | FileCheck %s
; RUN: not llc -mtriple=armv7-unknown-uefi -filetype=null %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ARM-ERR

define void @function() nounwind {
entry:
  ret void
}

; CHECK-LABEL: function
; ARM-ERR: error: Function 'function' uses ARM instructions, but the target does not support ARM mode execution.
