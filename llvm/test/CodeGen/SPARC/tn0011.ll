; RUN: llc < %s -mtriple=sparc -mattr=fix-tn0011,hasleoncasa | FileCheck %s

; CHECK: .p2align 4
; CHECK-NEXT: casa
define i32 @test_casarr(i32* %p, i32 %v) {
entry:
  %0 = atomicrmw nand i32* %p, i32 %v seq_cst
  ret i32 %0
}

; CHECK: .p2align 4
; CHECK-NEXT: swap
define i32 @test_swaprr(i32* %p, i32 %v) {
entry:
  %0 = atomicrmw xchg i32* %p, i32 %v seq_cst
  ret i32 %0
}

; CHECK: .p2align 4
; CHECK-NEXT: swap
define i32 @test_swapri(i32* %p, i32 %v) {
entry:
  %1 = getelementptr inbounds i32, ptr %p, i32 1
  %2 = atomicrmw xchg ptr %1, i32 %v seq_cst, align 4
  ret i32 %2
}

; CHECK: .p2align 4
; CHECK-NEXT: ldstub
define i32 @test_fence() {
entry:
  fence seq_cst
  ret i32 0
}

;; The swap is not moved into the delay slot of the branch, where it could not
;; be aligned.
; CHECK-LABEL: test_delay_slot:
; CHECK: be
; CHECK-NEXT: nop
; CHECK: .p2align 4
; CHECK-NEXT: swap
define i32 @test_delay_slot(i32 %x, ptr %p, i32 %v) {
entry:
  %cmp = icmp eq i32 %x, 0
  br i1 %cmp, label %target, label %exit
target:
  %old = atomicrmw xchg ptr %p, i32 %v monotonic
  %result = add i32 %old, 1
  ret i32 %result
exit:
  ret i32 7
}
