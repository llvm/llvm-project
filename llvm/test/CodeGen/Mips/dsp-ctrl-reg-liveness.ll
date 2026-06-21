; RUN: llc -mtriple=mips -mcpu=mips32r2 -mattr=+dsp -verify-machineinstrs \
; RUN:   -stop-after=finalize-isel < %s | FileCheck %s
; RUN: llc -mtriple=mips -mcpu=mips32r2 -mattr=+dsp -verify-machineinstrs \
; RUN:   < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=mips -mcpu=mips32r2 -mattr=+dsp -verify-machineinstrs \
; RUN:   -O0 -o /dev/null < %s

; DSPCCond is reserved like the other DSP control fields, so reads of it are
; plain implicit uses, and vector compares and selects do not clobber it.

; CHECK-LABEL: name: read_ccond
; CHECK: RDDSP 16, implicit $dspccond
define i32 @read_ccond() {
  %r = tail call i32 @llvm.mips.rddsp(i32 16)
  ret i32 %r
}

; CHECK-LABEL: name: read_all
; CHECK: RDDSP 63, implicit $dsppos, implicit $dspscount, implicit $dspcarry, implicit $dspoutflag, implicit $dspccond, implicit $dspefi
define i32 @read_all() {
  %r = tail call i32 @llvm.mips.rddsp(i32 63)
  ret i32 %r
}

; CHECK-LABEL: name: cmp_read
; CHECK: CMP_EQ_PH
; CHECK-NEXT: RDDSP 16, implicit $dspccond
define i32 @cmp_read(<2 x i16> %a, <2 x i16> %b) {
  tail call void @llvm.mips.cmp.eq.ph(<2 x i16> %a, <2 x i16> %b)
  %r = tail call i32 @llvm.mips.rddsp(i32 16)
  ret i32 %r
}

; CHECK-LABEL: name: wr_read
; CHECK: WRDSP %{{[0-9]+}}, 16, implicit-def $dspccond
; CHECK-NEXT: RDDSP 16, implicit $dspccond
define i32 @wr_read(i32 %x) {
  tail call void @llvm.mips.wrdsp(i32 %x, i32 16)
  %r = tail call i32 @llvm.mips.rddsp(i32 16)
  ret i32 %r
}

; CHECK-LABEL: name: pick_only
; CHECK: PICK_PH %{{[0-9]+}}, %{{[0-9]+}}, implicit $dspccond
define <2 x i16> @pick_only(<2 x i16> %a, <2 x i16> %b) {
  %r = tail call <2 x i16> @llvm.mips.pick.ph(<2 x i16> %a, <2 x i16> %b)
  ret <2 x i16> %r
}

; CHECK-LABEL: name: cmp_other_block
; CHECK: CMP_EQ_PH
; CHECK: RDDSP 16, implicit $dspccond
define i32 @cmp_other_block(<2 x i16> %a, <2 x i16> %b, i1 %c) {
entry:
  tail call void @llvm.mips.cmp.eq.ph(<2 x i16> %a, <2 x i16> %b)
  br i1 %c, label %then, label %exit
then:
  %r = tail call i32 @llvm.mips.rddsp(i32 16)
  ret i32 %r
exit:
  ret i32 0
}

; A vector select between the builtin compare and pick must not change ccond.

; ASM-LABEL: cmp_select_pick:
; ASM: cmp.eq.ph $4, $5
; ASM-NOT: {{cmp|pick|wrdsp}}
; ASM: pick.ph $2, $4, $5
define <2 x i16> @cmp_select_pick(<2 x i16> %a, <2 x i16> %b, <2 x i16> %x,
                                  <2 x i16> %y, ptr %p) {
  tail call void @llvm.mips.cmp.eq.ph(<2 x i16> %a, <2 x i16> %b)
  %c = icmp slt <2 x i16> %x, %y
  %s = select <2 x i1> %c, <2 x i16> %x, <2 x i16> %y
  store <2 x i16> %s, ptr %p
  %r = tail call <2 x i16> @llvm.mips.pick.ph(<2 x i16> %a, <2 x i16> %b)
  ret <2 x i16> %r
}

declare i32 @llvm.mips.rddsp(i32)
declare void @llvm.mips.wrdsp(i32, i32)
declare void @llvm.mips.cmp.eq.ph(<2 x i16>, <2 x i16>)
declare <2 x i16> @llvm.mips.pick.ph(<2 x i16>, <2 x i16>)
