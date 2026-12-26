; RUN: llc -verify-machineinstrs < %s -mtriple=powerpc-unknown-linux-gnu | FileCheck %s

declare i64 @foo()

; CHECK-LABEL: bar:
; CHECK: addic 4, 4, 1
; CHECK: addze 3, 3
define i64 @bar()
{
  %t = call i64 @foo()
  %s = add i64 %t, 1
  ret i64 %s
}
