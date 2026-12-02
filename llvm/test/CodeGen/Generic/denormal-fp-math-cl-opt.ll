; RUN: llc -denormal-fp-math=dynamic --denormal-fp-math-f32=preserve-sign -stop-after=finalize-isel < %s | FileCheck %s
; RUN: llc -denormal-fp-math=dynamic -denormal-fp-math-f32=ieee -denormal-fp-math-f16=preserve-sign -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=HALF
; RUN: llc -denormal-fp-math-f16=preserve-sign -stop-after=finalize-isel < %s | FileCheck %s --check-prefix=HALF-ONLY

; Check that the command line flag annotates the IR with the
; appropriate attributes.

; HALF: attributes #0 = { denormal_fpenv(dynamic, half: preservesign, float: ieee) }
; HALF-ONLY: attributes #0 = { denormal_fpenv(half: preservesign) }
; CHECK: attributes #0 = { denormal_fpenv(dynamic, float: preservesign) }
define float @foo(float %var) {
  ret float %var
}
