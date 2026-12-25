; RUN: llc -mtriple=hexagon -mcpu=hexagonv68 -O2 -verify-machineinstrs \
; RUN:   -stop-after=hwloops -o - %s | FileCheck %s --check-prefix=MIR
; RUN: llc -mtriple=hexagon -mcpu=hexagonv68 -O2 -verify-machineinstrs \
; RUN:   -o - %s | FileCheck %s --check-prefix=ASM
;
; Reduced from a loop that fills an array with successive integers. The
; post-increment store also updates the pointer induction variable. After the
; hardware loop replaces the comparison, its updated pointer is only used by
; the pointer PHI, whose only user is the store. Removing this register cycle
; must not remove the memory write.

; MIR-LABEL: name: fill
; MIR: J2_loop0r %bb.[[LOOP:[0-9]+]]
; MIR: bb.[[LOOP]].loop
; MIR: S2_storeri_pi
; MIR: ENDLOOP0 %bb.[[LOOP]]

; ASM-LABEL: fill:
; ASM: loop0([[LOOP:\.LBB[0-9]+_[0-9]+]],
; ASM: [[LOOP]]:
; ASM: memw(r{{[0-9]+}}++#4) = r{{[0-9]+}}
; ASM: endloop0

define void @fill(ptr %begin, ptr %end, i32 %value) {
entry:
  %nonempty = icmp ult ptr %begin, %end
  br i1 %nonempty, label %loop, label %exit

loop:
  %ptr = phi ptr [ %begin, %entry ], [ %ptr.next, %loop ]
  %i = phi i32 [ %value, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i32 %i, 1
  store i32 %i.next, ptr %ptr, align 4
  %ptr.next = getelementptr inbounds i32, ptr %ptr, i32 1
  %continue = icmp ult ptr %ptr.next, %end
  br i1 %continue, label %loop, label %exit

exit:
  ret void
}
