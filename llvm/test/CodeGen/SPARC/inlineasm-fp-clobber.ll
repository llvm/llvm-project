; RUN: llc -mtriple=sparcv9 -stop-after=finalize-isel < %s | FileCheck %s

;; %f32-%f62 exist only as the double registers D16-D31. Clobbers of them
;; must not be dropped.

; CHECK-LABEL: name: clobber_upper_f
; CHECK: INLINEASM &"", sideeffect attdialect
; CHECK-SAME: implicit-def dead early-clobber $d16
; CHECK-SAME: implicit-def dead early-clobber $d17
; CHECK-SAME: implicit-def dead early-clobber $d31
define void @clobber_upper_f() {
  call void asm sideeffect "", "~{f32},~{f34},~{f62}"()
  ret void
}

; CHECK-LABEL: name: clobber_upper_d
; CHECK: INLINEASM &"", sideeffect attdialect
; CHECK-SAME: implicit-def dead early-clobber $d16
; CHECK-SAME: implicit-def dead early-clobber $d31
define void @clobber_upper_d() {
  call void asm sideeffect "", "~{d16},~{d31}"()
  ret void
}

; CHECK-LABEL: name: clobber_lower_f
; CHECK: INLINEASM &"", sideeffect attdialect
; CHECK-SAME: implicit-def dead early-clobber $f0
; CHECK-SAME: implicit-def dead early-clobber $f31
define void @clobber_lower_f() {
  call void asm sideeffect "", "~{f0},~{f31}"()
  ret void
}
