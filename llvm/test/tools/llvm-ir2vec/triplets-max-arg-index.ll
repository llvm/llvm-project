; RUN: llvm-ir2vec triplets %s | FileCheck %s --check-prefix=NOLIMIT
; RUN: llvm-ir2vec triplets --max-arg-index=0 %s | FileCheck %s --check-prefix=NOLIMIT
; RUN: llvm-ir2vec triplets --max-arg-index=8 %s | FileCheck %s --check-prefix=MAX8
; RUN: llvm-ir2vec triplets --max-arg-index=2 %s | FileCheck %s --check-prefix=MAX2

declare void @callee(i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)

; The call has 11 operands: 10 arguments and the callee.
define void @many_operands(i32 %a) {
entry:
  call void @callee(i32 %a, i32 %a, i32 %a, i32 %a, i32 %a, i32 %a, i32 %a, i32 %a, i32 %a, i32 %a)
  ret void
}

; NOLIMIT: MAX_RELATION=12
; NOLIMIT: 57 87 11
; NOLIMIT-NEXT: 57 84 12

; MAX8: MAX_RELATION=10
; MAX8-NEXT: 57 72 0
; MAX8-NEXT: 57 87 2
; MAX8-NEXT: 57 87 3
; MAX8-NEXT: 57 87 4
; MAX8-NEXT: 57 87 5
; MAX8-NEXT: 57 87 6
; MAX8-NEXT: 57 87 7
; MAX8-NEXT: 57 87 8
; MAX8-NEXT: 57 87 9
; MAX8-NEXT: 57 87 10
; MAX8-NEXT: 57 87 10
; MAX8-NEXT: 57 84 10
; MAX8-NEXT: 57 0  1

; MAX2: MAX_RELATION=4
; MAX2-NEXT: 57 72 0
; MAX2-NEXT: 57 87 2
; MAX2-NEXT: 57 87 3
; MAX2-COUNT-8: 57 87 4
; MAX2-NEXT: 57 84 4
; MAX2-NEXT: 57 0  1
