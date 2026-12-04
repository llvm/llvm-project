; Instruction selection assumes MIPS32 or later, so functions for earlier ISAs
; fall back to SelectionDAG.

; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=mips1 -global-isel \
; RUN:   -global-isel-abort=2 -pass-remarks-missed='gisel*' < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MIPS1
; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=mips2 -global-isel \
; RUN:   -global-isel-abort=2 -pass-remarks-missed='gisel*' < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MIPS2
; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=mips4 -global-isel \
; RUN:   -global-isel-abort=2 -pass-remarks-missed='gisel*' < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MIPS2
; RUN: not --crash llc -mtriple=mipsel-linux-gnu -mcpu=mips1 -global-isel \
; RUN:   < %s 2>&1 | FileCheck %s --check-prefix=ERROR

; CHECK: remark: <unknown>:0:0: unable to lower arguments: i32 (i32, i32) (in function: mul)
; CHECK: warning: Instruction selection used fallback path for mul
; CHECK: remark: <unknown>:0:0: unable to lower arguments: void () (in function: fence)
; CHECK: warning: Instruction selection used fallback path for fence

; ERROR: LLVM ERROR: unable to lower arguments: i32 (i32, i32) (in function: mul)

define i32 @mul(i32 %a, i32 %b) {
; CHECK-LABEL: mul:
; CHECK:         mult $4, $5
; CHECK:         mflo $2
  %r = mul i32 %a, %b
  ret i32 %r
}

define void @fence() {
; CHECK-LABEL: fence:
; MIPS1:         #MEMBARRIER
; MIPS2:         sync
  fence seq_cst
  ret void
}
