; RUN: llc < %s -mtriple=x86_64-linux-gnu -mattr=+egpr,+avx -fast-isel -code-model=large -stop-after=finalize-isel | FileCheck %s
; RUN: llc < %s -mtriple=x86_64-linux-gnu -mattr=+egpr,+avx -fast-isel -code-model=large -relocation-model=pic -stop-after=finalize-isel | FileCheck %s --check-prefix=PIC

;; FastISel's large-code-model constant-pool load must constrain the address
;; base and index registers. VEX vmovsd cannot encode EGPRs.

define double @cp() {
; CHECK-LABEL: name: cp
; CHECK:         [[BASE:%[0-9]+]]:gr64_norex2 = MOV64ri %const.0
; CHECK-NEXT:    VMOVSDrm_alt [[BASE]], 1, $noreg, 0, $noreg
;
; PIC-LABEL: name: cp
; PIC:         [[INDEX:%[0-9]+]]:gr64_norex2_nosp = ADD64rr
; PIC:         [[BASE:%[0-9]+]]:gr64_norex2 = MOV64ri target-flags(x86-gotoff) %const.0
; PIC-NEXT:    VMOVSDrm_alt [[BASE]], 1, [[INDEX]], 0, $noreg
  ret double 1.5
}
