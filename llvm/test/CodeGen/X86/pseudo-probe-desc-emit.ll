; RUN: llc < %s -mtriple=x86_64-unknown-linux-gnu | FileCheck %s

;; A descriptor from older IR has no attributes operand: only the hash is
;; emitted.
; CHECK:      .section .pseudo_probe_desc,"",@progbits
; CHECK-NEXT: .quad 1
; CHECK-NEXT: .quad 4294967295
; CHECK-NEXT: .byte 3
; CHECK-NEXT: .ascii "old"
;; An attributes value that does not fit in the 4-bit field is dropped.
; CHECK-NEXT: .quad 2
; CHECK-NEXT: .quad 4294967295
; CHECK-NEXT: .byte 3
; CHECK-NEXT: .ascii "big"
;; Bits [60:63] of the hash field hold the attributes, so the hash keeps only
;; bits [0:59]: (2 << 60) | 0x0fffffffffffffff.
; CHECK-NEXT: .quad 3
; CHECK-NEXT: .quad 3458764513820540927
; CHECK-NEXT: .byte 4
; CHECK-NEXT: .ascii "mask"

!llvm.pseudo_probe_desc = !{!0, !1, !2}

!0 = !{i64 1, i64 4294967295, !"old"}
!1 = !{i64 2, i64 4294967295, !"big", i8 17}
!2 = !{i64 3, i64 -1, !"mask", i8 2}
