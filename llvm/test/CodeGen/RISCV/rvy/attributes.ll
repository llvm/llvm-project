;; Generate ELF attributes from llc for RVY capability pointer mode.
;; Kept function-less until l64pc128 ABI lowering lands, after which these
;; checks can move back into ../attributes.ll.

; RUN: llc -mtriple=riscv64 -mattr=+experimental-y %s -o - | FileCheck --check-prefix=RV64Y %s
; RUN: llc -mtriple=riscv64 -mattr=+experimental-y,+experimental-zcy %s -o - | FileCheck --check-prefix=RV64Y-ZCY %s
; RUN: llc -mtriple=riscv64 -mattr=+experimental-y,+experimental-zyhybrid %s -o - | FileCheck --check-prefix=RV64Y-ZYHYBRID %s

; RV64Y: .attribute 5, "rv64y0p911"
; RV64Y-ZCY: .attribute 5, "rv64y0p911_c2p0_zca1p0_zcy0p911"
; RV64Y-ZYHYBRID: .attribute 5, "rv64y0p911_zyhybrid0p911"
