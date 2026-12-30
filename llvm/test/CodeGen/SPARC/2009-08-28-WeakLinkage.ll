; RUN: llc -mtriple=sparc < %s | FileCheck %s

; CHECK: weak

define weak i32 @func() nounwind {
entry:
  ret i32 0
}
