; RUN: llc -mtriple=mips-unknown-linux-gnu < %s | FileCheck %s
; RUN: llc -mtriple=mips-unknown-linux-gnu -mips-tail-calls=0 < %s | FileCheck %s
; RUN: llc -mtriple=mips-unknown-linux-gnu -O0 < %s | FileCheck %s
; RUN: llc -mtriple=mips64-unknown-linux-gnu < %s | FileCheck %s
; RUN: llc -mtriple=mips64-unknown-linux-gnu -O0 < %s | FileCheck %s
; RUN: not --crash llc -mtriple=mips-unknown-linux-gnu -mattr=+mips16 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=MIPS16

; -mips-tail-calls is off by default. It only controls whether other calls
; are turned into tail calls. A musttail call is still made as a tail call.
; MIPS16 code has no tail calls, so musttail is still an error there.

; MIPS16: LLVM ERROR: failed to perform tail call elimination on a call site marked musttail

define internal i32 @callee(i32 %a) {
  ret i32 %a
}

; CHECK-LABEL: musttail_caller:
; CHECK:       j callee
; CHECK-NOT:   jal
define i32 @musttail_caller(i32 %a) {
  %ret = musttail call i32 @callee(i32 %a)
  ret i32 %ret
}

; CHECK-LABEL: tail_caller:
; CHECK:       jal callee
define i32 @tail_caller(i32 %a) {
  %ret = tail call i32 @callee(i32 %a)
  ret i32 %ret
}
