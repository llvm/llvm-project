; RUN: llc %s -o - -mtriple=arm64-apple-macosx -mcpu=apple-a13 -mattr=+use-postra-scheduler | FileCheck %s --check-prefixes=CHECK,NOFUSE
; RUN: llc %s -o - -mtriple=arm64-apple-macosx -mcpu=apple-a13 -mattr=+fuse-movz-movk,+use-postra-scheduler | FileCheck %s --check-prefixes=CHECK,FUSE
; RUN: llc %s -o - -mtriple=arm64-apple-macosx -mcpu=apple-a14 -mattr=+use-postra-scheduler | FileCheck %s --check-prefixes=CHECK,FUSE
; RUN: llc %s -o - -mtriple=arm64-apple-macosx -mcpu=apple-a14 -mattr=-fuse-movz-movk,+use-postra-scheduler | FileCheck %s --check-prefixes=CHECK,NOFUSE
; RUN: llc %s -o - -mtriple=arm64-apple-macosx -mcpu=apple-m6 -mattr=+use-postra-scheduler | FileCheck %s --check-prefixes=CHECK,FUSE

;; Constants are materialized by pseudos that are expanded into MOVZ+MOVK after
;; register allocation, so only the post-RA scheduler can observe the fusion.
;; Each function materializes two independent constants. Without fusion the
;; scheduler interleaves them, and with fusion each MOVZ stays next to its MOVK.

; CHECK-LABEL: movz_movk16_w:
; FUSE:        mov  [[R1:w[0-9]+]], #4660
; FUSE-NEXT:   movk [[R1]], #22136, lsl #16
; FUSE-NEXT:   mov  [[R2:w[0-9]+]], #17185
; FUSE-NEXT:   movk [[R2]], #39612, lsl #16
; NOFUSE:      mov  [[R1:w[0-9]+]], #4660
; NOFUSE-NEXT: mov  [[R2:w[0-9]+]], #17185
; NOFUSE-NEXT: movk [[R1]], #22136, lsl #16
; NOFUSE-NEXT: movk [[R2]], #39612, lsl #16
define i32 @movz_movk16_w(i32 %a, i32 %b) {
  %c = add i32 %a, 1450709556
  %d = add i32 %b, -1698938079
  %r = mul i32 %c, %d
  ret i32 %r
}

; CHECK-LABEL: movz_movk32_x:
; FUSE:        mov  [[R1:x[0-9]+]], #4660
; FUSE-NEXT:   movk [[R1]], #22136, lsl #32
; FUSE-NEXT:   mov  [[R2:x[0-9]+]], #17185
; FUSE-NEXT:   movk [[R2]], #39612, lsl #32
; NOFUSE:      mov  [[R1:x[0-9]+]], #4660
; NOFUSE-NEXT: mov  [[R2:x[0-9]+]], #17185
; NOFUSE-NEXT: movk [[R1]], #22136, lsl #32
; NOFUSE-NEXT: movk [[R2]], #39612, lsl #32
define i64 @movz_movk32_x(i64 %a, i64 %b) {
  %c = add i64 %a, 95073396068916
  %d = add i64 %b, 170132244546337
  %r = mul i64 %c, %d
  ret i64 %r
}

; CHECK-LABEL: movz_movk48_x:
; FUSE:        mov  [[R1:x[0-9]+]], #4660
; FUSE-NEXT:   movk [[R1]], #22136, lsl #48
; FUSE-NEXT:   mov  [[R2:x[0-9]+]], #17185
; FUSE-NEXT:   movk [[R2]], #39612, lsl #48
; NOFUSE:      mov  [[R1:x[0-9]+]], #4660
; NOFUSE-NEXT: mov  [[R2:x[0-9]+]], #17185
; NOFUSE-NEXT: movk [[R1]], #22136, lsl #48
; NOFUSE-NEXT: movk [[R2]], #39612, lsl #48
define i64 @movz_movk48_x(i64 %a, i64 %b) {
  %c = add i64 %a, 6230730084467085876
  %d = add i64 %b, -7296957296247028959
  %r = mul i64 %c, %d
  ret i64 %r
}

; CHECK-LABEL: movz16_movk32_x:
; FUSE:        mov  [[R1:x[0-9]+]], #305397760
; FUSE-NEXT:   movk [[R1]], #22136, lsl #32
; FUSE-NEXT:   mov  [[R2:x[0-9]+]], #1126236160
; FUSE-NEXT:   movk [[R2]], #39612, lsl #32
; NOFUSE:      mov  [[R1:x[0-9]+]], #305397760
; NOFUSE-NEXT: mov  [[R2:x[0-9]+]], #1126236160
; NOFUSE-NEXT: movk [[R1]], #22136, lsl #32
; NOFUSE-NEXT: movk [[R2]], #39612, lsl #32
define i64 @movz16_movk32_x(i64 %a, i64 %b) {
  %c = add i64 %a, 95073701462016
  %d = add i64 %b, 170133370765312
  %r = mul i64 %c, %d
  ret i64 %r
}

; CHECK-LABEL: movz16_movk48_x:
; FUSE:        mov  [[R1:x[0-9]+]], #305397760
; FUSE-NEXT:   movk [[R1]], #22136, lsl #48
; FUSE-NEXT:   mov  [[R2:x[0-9]+]], #1126236160
; FUSE-NEXT:   movk [[R2]], #39612, lsl #48
; NOFUSE:      mov  [[R1:x[0-9]+]], #305397760
; NOFUSE-NEXT: mov  [[R2:x[0-9]+]], #1126236160
; NOFUSE-NEXT: movk [[R1]], #22136, lsl #48
; NOFUSE-NEXT: movk [[R2]], #39612, lsl #48
define i64 @movz16_movk48_x(i64 %a, i64 %b) {
  %c = add i64 %a, 6230730084772478976
  %d = add i64 %b, -7296957295120809984
  %r = mul i64 %c, %d
  ret i64 %r
}

; CHECK-LABEL: movz32_movk48_x:
; FUSE:        mov  [[R1:x[0-9]+]], #20014547599360
; FUSE-NEXT:   movk [[R1]], #22136, lsl #48
; FUSE-NEXT:   mov  [[R2:x[0-9]+]], #73809012981760
; FUSE-NEXT:   movk [[R2]], #39612, lsl #48
; NOFUSE:      mov  [[R1:x[0-9]+]], #20014547599360
; NOFUSE-NEXT: mov  [[R2:x[0-9]+]], #73809012981760
; NOFUSE-NEXT: movk [[R1]], #22136, lsl #48
; NOFUSE-NEXT: movk [[R2]], #39612, lsl #48
define i64 @movz32_movk48_x(i64 %a, i64 %b) {
  %c = add i64 %a, 6230750099014680576
  %d = add i64 %b, -7296883487234064384
  %r = mul i64 %c, %d
  ret i64 %r
}
