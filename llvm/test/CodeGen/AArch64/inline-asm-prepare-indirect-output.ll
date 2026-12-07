; RUN: opt %s -passes=inline-asm-prepare -S -o - | FileCheck %s

; Once INLINEASM_BR is a terminator, nothing can follow it in its block,
; including the store of an indirect register output ("=*r"). InlineAsmPrepare
; turns such an output into a direct one, and stores the landingpad's value at
; the top of each successor. An indirect memory output ("=*m") is written by the
; asm itself, so it's left alone.
;
; The checks are hand-written so that they state the invariant.

define void @test_indirect_reg_output(ptr %p) {
; CHECK-LABEL: define void @test_indirect_reg_output(
; CHECK:         [[R:%.*]] = callbr i32 asm "", "=r,!i"()
; CHECK-NEXT:            to label %[[A:.*]] [label %[[B:.*]]]
; CHECK:       [[A]]:
; CHECK-NEXT:    [[LP:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    store i32 [[LP]], ptr %p
; CHECK-NEXT:    ret void
; CHECK:       [[B]]:
; CHECK-NEXT:    [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    store i32 [[LP2]], ptr %p
; CHECK-NEXT:    ret void
entry:
  callbr void asm "", "=*r,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}

; The early-clobber marker stays on the rewritten output.
define void @test_indirect_earlyclobber_output(ptr %p) {
; CHECK-LABEL: define void @test_indirect_earlyclobber_output(
; CHECK:         [[R:%.*]] = callbr i32 asm "", "=&r,!i"()
; CHECK:         [[LP:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    store i32 [[LP]], ptr %p
; CHECK:         [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    store i32 [[LP2]], ptr %p
entry:
  callbr void asm "", "=*&r,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}

; With a direct output too, the result becomes a struct. The direct output's
; users read element 0, and the stores read element 1.
define i32 @test_indirect_reg_and_direct(ptr %p) {
; CHECK-LABEL: define i32 @test_indirect_reg_and_direct(
; CHECK:         [[R:%.*]] = callbr { i32, i32 } asm "", "=r,=r,!i"()
; CHECK-NEXT:            to label %[[A:.*]] [label %[[B:.*]]]
; CHECK:       [[A]]:
; CHECK-NEXT:    [[LP:%.*]] = call { i32, i32 } @llvm.callbr.landingpad.{{.*}}({ i32, i32 } [[R]])
; CHECK-DAG:     [[IND:%.*]] = extractvalue { i32, i32 } [[LP]], 1
; CHECK-DAG:     store i32 [[IND]], ptr %p
; CHECK-DAG:     [[DIR:%.*]] = extractvalue { i32, i32 } [[LP]], 0
; CHECK:         ret i32 [[DIR]]
; CHECK:       [[B]]:
; CHECK-NEXT:    [[LP2:%.*]] = call { i32, i32 } @llvm.callbr.landingpad.{{.*}}({ i32, i32 } [[R]])
; CHECK-DAG:     [[IND2:%.*]] = extractvalue { i32, i32 } [[LP2]], 1
; CHECK-DAG:     store i32 [[IND2]], ptr %p
; CHECK-DAG:     [[DIR2:%.*]] = extractvalue { i32, i32 } [[LP2]], 0
; CHECK:         ret i32 [[DIR2]]
entry:
  %r = callbr i32 asm "", "=r,=*r,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret i32 %r
b:
  ret i32 %r
}

; The asm writes a memory output itself, so nothing changes.
define void @test_indirect_mem_output(ptr %p) {
; CHECK-LABEL: define void @test_indirect_mem_output(
; CHECK:         callbr void asm "# $0", "=*m,!i"(ptr elementtype(i32) %p)
; CHECK-NOT:     landingpad
; CHECK:         ret void
entry:
  callbr void asm "# $0", "=*m,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}

; An indirect output that allows memory is lowered to memory, so the asm
; writes it and nothing changes. Rewriting it to a direct "=rm" would also hit
; the "Can only indirectify direct input operands!" assertion until the "rm"
; stack (#214061) lands.
define void @test_indirect_rm_output(ptr %p) {
; CHECK-LABEL: define void @test_indirect_rm_output(
; CHECK:         callbr void asm "# $0", "=*rm,!i"(ptr elementtype(i32) %p)
; CHECK-NOT:     landingpad
; CHECK:         ret void
entry:
  callbr void asm "# $0", "=*rm,!i"(ptr elementtype(i32) %p)
          to label %a [label %b]
a:
  ret void
b:
  ret void
}
