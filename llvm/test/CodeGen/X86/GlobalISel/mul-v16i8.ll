; RUN: llc -mtriple=x86_64-linux-gnu -global-isel -global-isel-abort=1 < %s | FileCheck %s
; RUN: llc -mtriple=x86_64-linux-gnu -global-isel -global-isel-abort=1 -stop-after=legalizer < %s | FileCheck %s --check-prefix=STACK-ALIGN

; Byte-lane vector multiply has no packed encoding. GlobalISel used to
; scalarize G_MUL of <16 x i8> and then fail while legalizing the non-constant
; G_BUILD_VECTOR it created (#216655). Custom lowering keeps the legalizer /
; selector path well-defined under -global-isel-abort=1.
define <16 x i8> @vecmul16(<16 x i8> %a, <16 x i8> %b) {
; CHECK-LABEL: vecmul16:
; CHECK-COUNT-2: movaps %xmm{{[0-9]+}}, {{.*}}(%rsp)
; CHECK-COUNT-16: imulb
; CHECK-NOT: imulb
; CHECK: movaps {{.*}}(%rsp), %xmm0
; CHECK: retq
  %r = mul <16 x i8> %a, %b
  ret <16 x i8> %r
}

; The vector memory operands must reflect the 4-byte frame object alignment.
define <16 x i8> @vecmul16_no_realign(<16 x i8> %a, <16 x i8> %b) alignstack(4) "no-realign-stack" {
; CHECK-LABEL: vecmul16_no_realign:
; CHECK-COUNT-2: movups %xmm{{[0-9]+}},
; CHECK: movups {{.*}}(%rsp), %xmm0
; CHECK: retq
; STACK-ALIGN-LABEL: name: vecmul16_no_realign
; STACK-ALIGN: G_STORE {{.*}} :: (store (<16 x s8>) into %stack.0, align 4)
; STACK-ALIGN: G_STORE {{.*}} :: (store (<16 x s8>) into %stack.1, align 4)
; STACK-ALIGN: G_LOAD {{.*}} :: (load (<16 x s8>) from %stack.2, align 4)
  %r = mul <16 x i8> %a, %b
  ret <16 x i8> %r
}
