; RUN: not opt -mtriple=x86_64-- -passes='require<libcall-lowering-info>,expand-ir-insts' -disable-output %s 2>&1 | FileCheck %s

; The integer to floating-point expansion assembles a single IEEE-style bit
; pattern, which cannot represent ppc_fp128 (a pair of doubles).

; CHECK: error: unsupported floating-point type in integer to floating-point conversion expansion
define ppc_fp128 @ui129_to_ppc_fp128(i129 %a) {
  %r = uitofp i129 %a to ppc_fp128
  ret ppc_fp128 %r
}
