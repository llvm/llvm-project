; RUN: llc -mtriple=powerpc64le-unknown-linux-gnu < %s | FileCheck %s

; The low 64 bits of each element hold the sign, so fabs must stay.
define <2 x i64> @fabs_v2_low_bits(<2 x ppc_fp128> %v) {
; CHECK-LABEL: fabs_v2_low_bits:
; CHECK-COUNT-2: xsabsdp
  %a = call <2 x ppc_fp128> @llvm.fabs.v2ppcf128(<2 x ppc_fp128> %v)
  %b = bitcast <2 x ppc_fp128> %a to <2 x i128>
  %t = trunc <2 x i128> %b to <2 x i64>
  ret <2 x i64> %t
}
