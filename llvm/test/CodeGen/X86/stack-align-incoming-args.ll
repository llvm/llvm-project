; RUN: llc -O0 -mtriple=x86_64-linux-gnu -mattr=+sse2,-avx -verify-machineinstrs < %s | FileCheck %s --implicit-check-not='andq {{.*}}, %rsp'
; RUN: llc -O0 -mtriple=x86_64-linux-gnu -mattr=+sse2,-avx -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not='andq {{.*}}, %rsp'
; RUN: llc -mtriple=x86_64-linux-gnu -mattr=+sse2,-avx -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not='andq {{.*}}, %rsp'

; The seventh argument has an ABI stack slot even though the callee's stack
; frame has a lower alignment and cannot be realigned.
define i64 @incoming_stack_arg(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e,
                               i64 %f, i64 %g) alignstack(4) "no-realign-stack" nounwind {
; CHECK-LABEL: incoming_stack_arg:
; CHECK:       movq 8(%rsp), %rax
; CHECK-NEXT:  retq
  ret i64 %g
}

define <20 x i8> @mul_abi_20(<20 x i8> %a, <20 x i8> %b) alignstack(4) "no-realign-stack" nounwind {
; CHECK-LABEL: mul_abi_20:
; CHECK:       pmullw
; CHECK:       retq
  %r = mul <20 x i8> %a, %b
  ret <20 x i8> %r
}
