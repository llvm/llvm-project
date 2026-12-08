;; Path cloning and the basic block address map treat an asm goto like a
;; direct branch to its default destination: its indirect targets can't be on
;; a cloned path, so only the default edge is ever retargeted.

;; The block that ends in the asm is cloned, and the clone of its default
;; destination is laid out after it, so the clone's branch to it is removed.
; RUN: echo 'v1' > %t
; RUN: echo 'f test_clone' >> %t
; RUN: echo 'p 0 1 2' >> %t
; RUN: echo 'c 0 1.1 2.1 1 2 3 4' >> %t
; RUN: llc < %s -mtriple=x86_64-pc-linux -function-sections -basic-block-sections=%t -verify-machineinstrs 2> %t.err | FileCheck %s
; RUN: count 0 < %t.err

;; The asm's block falls through, but has no indirect branch.
; RUN: llc < %s -mtriple=x86_64-pc-linux -basic-block-address-map -filetype=obj -o %t.o
; RUN: llvm-readobj --bb-addr-map %t.o | FileCheck %s --check-prefix=MAP

declare void @effect(i32 zeroext)

define void @test_clone(i1 %a) {
b0:
  call void @effect(i32 0)
  br i1 %a, label %b1, label %b3
b1:
  call void @effect(i32 1)
  callbr void asm sideeffect "", "!i"() to label %b2 [label %b4]
b2:
  call void @effect(i32 2)
  ret void
b3:
  call void @effect(i32 3)
  ret void
b4:
  call void @effect(i32 4)
  ret void
}

; CHECK-LABEL: test_clone:
; CHECK:       # %bb.0:        # %b0
; CHECK:         je .LBB0_3
; CHECK-NEXT:  # %bb.6:        # %b1
; CHECK:         #APP
; CHECK-NEXT:    #NO_APP
; CHECK-NEXT:  # %bb.7:        # %b2
; CHECK:       # %bb.1:        # %b1
; CHECK:         #APP
; CHECK-NEXT:    #NO_APP
; CHECK-NEXT:  # %bb.2:        # %b2

; MAP:       Name: test_clone
; MAP:         ID: 1
; MAP-NOT:     ID:
; MAP:         CanFallThrough: Yes
; MAP-NEXT:    HasIndirectBranch: No
