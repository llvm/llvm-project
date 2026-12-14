; RUN: split-file %s %t
; RUN: llc -mtriple=aarch64-linux-gnu -mattr=+sve -filetype=null %t/whilelt.ll
; RUN: llc -mtriple=aarch64-linux-gnu -mattr=+sme -filetype=null %t/whilelt-streaming.ll
; RUN: llc -mtriple=aarch64-linux-gnu -mattr=+sve -filetype=null %t/whilelt-compatible.ll
; RUN: llc -mtriple=aarch64-linux-gnu -mattr=+sve,+sve2 -filetype=null %t/whilege.ll
; RUN: llc -mtriple=aarch64-linux-gnu -mattr=+sme -filetype=null %t/whilege-streaming.ll
; RUN: not llc -mtriple=aarch64-linux-gnu -filetype=null %t/whilelt.ll 2>&1 | FileCheck %s --check-prefix=NO-SVE
; RUN: not llc -mtriple=aarch64-linux-gnu -mattr=+sve -filetype=null %t/whilelt-streaming.ll 2>&1 | FileCheck %s --check-prefix=STREAMING-SME
; RUN: not llc -mtriple=aarch64-linux-gnu -mattr=+sve -filetype=null %t/whilege.ll 2>&1 | FileCheck %s --check-prefix=NO-SVE2
; RUN: not llc -mtriple=aarch64-linux-gnu -mattr=+sve -force-streaming-compatible -filetype=null %t/whilege-compatible.ll 2>&1 | FileCheck %s --check-prefix=COMPATIBLE-SME

; NO-SVE: intrinsic 'llvm.aarch64.sve.whilelt.nxv4i1.i64' in function 'whilelt' requires sve in non-streaming mode
; STREAMING-SME: streaming SVE functions require SME
; NO-SVE2: intrinsic 'llvm.aarch64.sve.whilege.nxv4i1.i64' in function 'whilege' requires sve,(sve2|sme) in non-streaming mode
; COMPATIBLE-SME: intrinsic 'llvm.aarch64.sve.whilege.nxv4i1.i64' in function 'whilege_compatible' requires sve,(sve2|sme) in non-streaming mode

;--- whilelt.ll
declare <vscale x 4 x i1> @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64, i64)

define <vscale x 4 x i1> @whilelt(i64 %a, i64 %b) {
  %result = call <vscale x 4 x i1> @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64 %a, i64 %b)
  ret <vscale x 4 x i1> %result
}

;--- whilelt-streaming.ll
declare <vscale x 4 x i1> @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64, i64)

define <vscale x 4 x i1> @whilelt_streaming(i64 %a, i64 %b) "aarch64_pstate_sm_enabled" {
  %result = call <vscale x 4 x i1> @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64 %a, i64 %b)
  ret <vscale x 4 x i1> %result
}

;--- whilelt-compatible.ll
declare <vscale x 4 x i1> @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64, i64)

define <vscale x 4 x i1> @whilelt_compatible(i64 %a, i64 %b) "aarch64_pstate_sm_compatible" {
  %result = call <vscale x 4 x i1> @llvm.aarch64.sve.whilelt.nxv4i1.i64(i64 %a, i64 %b)
  ret <vscale x 4 x i1> %result
}


;--- whilege.ll
declare <vscale x 4 x i1> @llvm.aarch64.sve.whilege.nxv4i1.i64(i64, i64)
define <vscale x 4 x i1> @whilege(i64 %a, i64 %b) {
  %result = call <vscale x 4 x i1> @llvm.aarch64.sve.whilege.nxv4i1.i64(i64 %a, i64 %b)
  ret <vscale x 4 x i1> %result
}

;--- whilege-streaming.ll
declare <vscale x 4 x i1> @llvm.aarch64.sve.whilege.nxv4i1.i64(i64, i64)
define <vscale x 4 x i1> @whilege_streaming(i64 %a, i64 %b) "aarch64_pstate_sm_enabled" {
  %result = call <vscale x 4 x i1> @llvm.aarch64.sve.whilege.nxv4i1.i64(i64 %a, i64 %b)
  ret <vscale x 4 x i1> %result
}

;--- whilege-compatible.ll
declare <vscale x 4 x i1> @llvm.aarch64.sve.whilege.nxv4i1.i64(i64, i64)
define <vscale x 4 x i1> @whilege_compatible(i64 %a, i64 %b) "aarch64_pstate_sm_compatible" {
  %result = call <vscale x 4 x i1> @llvm.aarch64.sve.whilege.nxv4i1.i64(i64 %a, i64 %b)
  ret <vscale x 4 x i1> %result
}
