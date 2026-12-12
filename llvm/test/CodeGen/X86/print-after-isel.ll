; RUN: llc -mtriple=x86_64 -enable-new-pm -print-after-isel -o /dev/null %s 2>&1 | FileCheck %s

; CHECK:      # After Instruction Selection:
; CHECK-NEXT: # Machine code for function test:
define void @test() {
  ret void
}
