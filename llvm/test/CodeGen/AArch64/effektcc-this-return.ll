; RUN: llc -mtriple=arm64-apple-macosx -reserve-regs-for-regalloc=X20,X21 -stop-after=finalize-isel < %s | FileCheck %s

; A function that returns its first argument: under effektcc the argument is in
; x22 and the result in x0, so the call must not preserve x0 (or any register).

declare effektcc i64 @identity(i64 returned)

define effektcc i64 @caller(i64 %a) {
; CHECK-LABEL: name: caller
; CHECK: STATEPOINT {{.*}}@identity, {{.*}}csr_aarch64_noregs
; CHECK-NOT: ThisReturn
  %r = call effektcc i64 @identity(i64 %a)
  ret i64 %r
}
