; RUN: llc -mtriple=sparcv9 -relocation-model=static -code-model=large \
; RUN:   -filetype=obj < %s | llvm-readobj -r - | FileCheck %s

;; In the abs64 code model the low 32 bits of an address are built with
;; %lm, as in GCC. %hi would give R_SPARC_HI22, which checks that the
;; address fits in 32 bits, so data above 4 GiB would fail to link.

; CHECK-NOT: R_SPARC_HI22
; CHECK:     R_SPARC_LM22 g 0x0
; CHECK:     R_SPARC_LO10 g 0x0
; CHECK:     R_SPARC_HH22 g 0x0
; CHECK:     R_SPARC_HM10 g 0x0
;; The address of the GOT, here for initial-exec TLS, is built the same way.
; CHECK:     R_SPARC_HH22 _GLOBAL_OFFSET_TABLE_ 0x0
; CHECK:     R_SPARC_HM10 _GLOBAL_OFFSET_TABLE_ 0x0
; CHECK:     R_SPARC_LM22 _GLOBAL_OFFSET_TABLE_ 0x0
; CHECK:     R_SPARC_LO10 _GLOBAL_OFFSET_TABLE_ 0x0
; CHECK-NOT: R_SPARC_HI22

@g = global i32 0
@ie = external thread_local(initialexec) global i32

define i32 @load_g() {
  %v = load i32, ptr @g
  ret i32 %v
}

define i32 @load_ie() {
  %v = load i32, ptr @ie
  ret i32 %v
}
