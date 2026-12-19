; RUN: llc -mtriple=armv6a-none-eabi %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-ARM,CHECK-V6A
; RUN: llc -mtriple=armv7a-none-eabi %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-ARM,CHECK-V7A
; RUN: llc -mtriple=thumbv6m-none-eabi %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-THM,CHECK-T1,CHECK-V6M
; RUN: llc -mtriple=thumbv8m.base-none-eabi %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-THM,CHECK-T1,CHECK-V8M
; RUN: llc -mtriple=thumbv7m-none-eabi %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-THM,CHECK-T2

; Test edge cases of cost-based CMP immediate and CMP vs. CMN selection,
; as well as CMN to 16-bit ADDS transforms on Thumb.

; Check constant of 256 is always adjusted to 255.
define i32 @sge_near8bit(i32 %a) {
; CHECK-LABEL: sge_near8bit:
; CHECK: cmp     r0, #255
  %b = icmp sge i32 %a, 256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @slt_near8bit(i32 %a) {
; CHECK-LABEL: slt_near8bit:
; CHECK: cmp     r0, #255
  %b = icmp slt i32 %a, 256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @uge_near8bit(i32 %a) {
; CHECK-LABEL: uge_near8bit:
; CHECK-ARM: cmp     r0, #255
; CHECK-T1:  lsrs    r0, r0, #8
; CHECK-T2:  cmp     r0, #255
  %b = icmp uge i32 %a, 256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @ult_near8bit(i32 %a) {
; CHECK-LABEL: ult_near8bit:
; CHECK: cmp     r0, #255
  %b = icmp ult i32 %a, 256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Check constant of -256 is always adjusted to CMN/ADDS 255.
define i32 @sgt_neg_near8bit(i32 %a) {
; CHECK-LABEL: sgt_neg_near8bit:
; CHECK-ARM: cmn     r0, #255
; CHECK-THM: adds    r0, #255
  %b = icmp sgt i32 %a, -256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @sle_neg_near8bit(i32 %a) {
; CHECK-LABEL: sle_neg_near8bit:
; CHECK-ARM: cmn     r0, #255
; CHECK-THM: adds    r0, #255
  %b = icmp sle i32 %a, -256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @ugt_neg_near8bit(i32 %a) {
; CHECK-LABEL: ugt_neg_near8bit:
; CHECK-ARM: cmn     r0, #255
; CHECK-THM: adds    r0, #255
  %b = icmp ugt i32 %a, -256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @ule_neg_near8bit(i32 %a) {
; CHECK-LABEL: ule_neg_near8bit:
; CHECK-ARM: cmn     r0, #255
; CHECK-THM: adds    r0, #255
  %b = icmp ule i32 %a, -256
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Return %a in one of the branches, to select 3-operand adds.
; Adjustment to CMN 7 is not guaranteed in ARM mode.
define i32 @sgt_neg_near3bit(i32 %a) {
; CHECK-LABEL: sgt_neg_near3bit:
; CHECK-ARM: cmn     r0, #{{7|8}}
; CHECK-THM: adds    {{r[1-7]}}, r0, #7
  %b = icmp sgt i32 %a, -8
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 %a
}

define i32 @sle_neg_near3bit(i32 %a) {
; CHECK-LABEL: sle_neg_near3bit:
; CHECK-ARM: cmn     r0, #{{7|8}}
; CHECK-THM: adds    {{r[1-7]}}, r0, #7
  %b = icmp sle i32 %a, -8
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 %a
}

define i32 @ugt_neg_near3bit(i32 %a) {
; CHECK-LABEL: ugt_neg_near3bit:
; CHECK-ARM: cmn     r0, #{{7|8}}
; CHECK-THM: adds    {{r[1-7]}}, r0, #7
  %b = icmp ugt i32 %a, -8
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 %a
}

define i32 @ule_neg_near3bit(i32 %a) {
; CHECK-LABEL: ule_neg_near3bit:
; CHECK-ARM: cmn     r0, #{{7|8}}
; CHECK-THM: adds    {{r[1-7]}}, r0, #7
  %b = icmp ule i32 %a, -8
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 %a
}

; Check constant of 511 is adjusted to 510 when preferable.
; This should be guaranteed on V6M (2-piece constant materialization)
; and Thumb-2 (valid immediate value). V6A can materialize either
; 510 or 511 with 2-piece materialization.
define i32 @sge_near2piece(i32 %a) {
; CHECK-LABEL: sge_near2piece:
; CHECK-V6A: mov     [[CONST:r[0-9]+]], #{{254|255}}
; CHECK-V6A: orr     [[CONST]], [[CONST]], #256
; CHECK-V7A: movw    [[CONST:r[0-9]+]], #{{510|511}}
; CHECK-ARM: cmp     r0, [[CONST]]
; CHECK-V6M: movs    [[CONST:r[0-7]]], #255
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #1
; CHECK-V8M: movw    [[CONST:r[0-7]]], #{{510|511}}
; CHECK-T1:  cmp     r0, [[CONST]]
; CHECK-T2:  cmp.w   r0, #510
  %b = icmp sge i32 %a, 511
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @slt_near2piece(i32 %a) {
; CHECK-LABEL: slt_near2piece:
; CHECK-V6A: mov     [[CONST:r[0-9]+]], #{{254|255}}
; CHECK-V6A: orr     [[CONST]], [[CONST]], #256
; CHECK-V7A: movw    [[CONST:r[0-9]+]], #{{510|511}}
; CHECK-ARM: cmp     r0, [[CONST]]
; CHECK-V6M: movs    [[CONST:r[0-7]]], #255
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #1
; CHECK-V8M: movw    [[CONST:r[0-7]]], #{{510|511}}
; CHECK-T1:  cmp     r0, [[CONST]]
; CHECK-T2:  cmp.w   r0, #510
  %b = icmp slt i32 %a, 511
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Check constant of -511 is adjusted to CMN 510/511 when preferable.
; V6A does not transform to CMN because negative constant materialization
; has the same cost as positive.
define i32 @sgt_neg_near2piece(i32 %a) {
; CHECK-LABEL: sgt_neg_near2piece:
; CHECK-V6A: mvn     [[CONST:r[0-9]+]], #{{253|254}}
; CHECK-V6A: sub     [[CONST]], [[CONST]], #256
; CHECK-V6A: cmp     r0, [[CONST]]
; CHECK-V7A: movw    [[CONST:r[0-9]+]], #{{510|511}}
; CHECK-V7A: cmn     r0, [[CONST]]
; CHECK-V6M: movs    [[CONST:r[0-7]]], #255
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #1
; CHECK-V8M: movw    [[CONST:r[0-7]]], #{{510|511}}
; CHECK-T1:  cmn     r0, [[CONST]]
; CHECK-T2:  cmn.w   r0, #510
  %b = icmp sgt i32 %a, -511
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @sle_neg_near2piece(i32 %a) {
; CHECK-LABEL: sle_neg_near2piece:
; CHECK-V6A: mvn     [[CONST:r[0-9]+]], #{{253|254}}
; CHECK-V6A: sub     [[CONST]], [[CONST]], #256
; CHECK-V6A: cmp     r0, [[CONST]]
; CHECK-V7A: movw    [[CONST:r[0-9]+]], #{{510|511}}
; CHECK-V7A: cmn     r0, [[CONST]]
; CHECK-V6M: movs    [[CONST:r[0-7]]], #255
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #1
; CHECK-V8M: movw    [[CONST:r[0-7]]], #{{510|511}}
; CHECK-T1:  cmn     r0, [[CONST]]
; CHECK-T2:  cmn.w   r0, #510
  %b = icmp sle i32 %a, -511
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Check constant of 65536 is adjusted to 65535 when preferable.
; This should happen only on V8M, which cannot use an immediate
; of 65536 but can use MOVW.
define i32 @sge_near16bit(i32 %a) {
; CHECK-LABEL: sge_near16bit:
; CHECK-ARM: cmp     r0, #65536
; CHECK-V6M: movs    [[CONST:r[0-7]]], #1
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #16
; CHECK-V8M: movw    [[CONST:r[0-7]]], #65535
; CHECK-T1:  cmp     r0, [[CONST]]
; CHECK-T2:  cmp.w   r0, #65536
  %b = icmp sge i32 %a, 65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @slt_near16bit(i32 %a) {
; CHECK-LABEL: slt_near16bit:
; CHECK-ARM: cmp     r0, #65536
; CHECK-V6M: movs    [[CONST:r[0-7]]], #1
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #16
; CHECK-V8M: movw    [[CONST:r[0-7]]], #65535
; CHECK-T1:  cmp     r0, [[CONST]]
; CHECK-T2:  cmp.w   r0, #65536
  %b = icmp slt i32 %a, 65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Check constant of 65536 is adjusted to 65537 when preferable.
; This should happen only on T2, which will prefer a splat immedate
; over a rotated immediate.
define i32 @sgt_near16bit(i32 %a) {
; CHECK-LABEL: sgt_near16bit:
; CHECK-ARM: cmp     r0, #65536
; CHECK-T1:  movs    [[CONST:r[0-7]]], #1
; CHECK-T1:  lsls    [[CONST]], [[CONST]], #16
; CHECK-T1:  cmp     r0, [[CONST]]
; CHECK-T2:  cmp.w   r0, #65537
  %b = icmp sgt i32 %a, 65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @sle_near16bit(i32 %a) {
; CHECK-LABEL: sle_near16bit:
; CHECK-ARM: cmp     r0, #65536
; CHECK-T1:  movs    [[CONST:r[0-7]]], #1
; CHECK-T1:  lsls    [[CONST]], [[CONST]], #16
; CHECK-T1:  cmp     r0, [[CONST]]
; CHECK-T2:  cmp.w   r0, #65537
  %b = icmp sle i32 %a, 65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Check constant of -65536 is adjusted to CMN 65535/65536.
; 65535 should happen only on V8M, which cannot use an immediate
; of 65536 but can use MOVW.
define i32 @sgt_neg_near16bit(i32 %a) {
; CHECK-LABEL: sgt_neg_near16bit:
; CHECK-ARM: cmn     r0, #65536
; CHECK-V6M: movs    [[CONST:r[0-7]]], #1
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #16
; CHECK-V8M: movw    [[CONST:r[0-7]]], #65535
; CHECK-T1:  cmn     r0, [[CONST]]
; CHECK-T2:  cmn.w   r0, #65536
  %b = icmp sgt i32 %a, -65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @sle_neg_near16bit(i32 %a) {
; CHECK-LABEL: sle_neg_near16bit:
; CHECK-ARM: cmn     r0, #65536
; CHECK-V6M: movs    [[CONST:r[0-7]]], #1
; CHECK-V6M: lsls    [[CONST]], [[CONST]], #16
; CHECK-V8M: movw    [[CONST:r[0-7]]], #65535
; CHECK-T1:  cmn     r0, [[CONST]]
; CHECK-T2:  cmn.w   r0, #65536
  %b = icmp sle i32 %a, -65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

; Check constant of -65536 is adjusted to CMN 65536/65537.
; 65537 should happen only on T2, which will prefer a splat immedate
; over a rotated immediate.
define i32 @sge_neg_near16bit(i32 %a) {
; CHECK-LABEL: sge_neg_near16bit:
; CHECK-ARM: cmn     r0, #65536
; CHECK-T1:  movs    [[CONST:r[0-7]]], #1
; CHECK-T1:  lsls    [[CONST]], [[CONST]], #16
; CHECK-T1:  cmn     r0, [[CONST]]
; CHECK-T2:  cmn.w   r0, #65537
  %b = icmp sge i32 %a, -65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}

define i32 @slt_neg_near16bit(i32 %a) {
; CHECK-LABEL: slt_neg_near16bit:
; CHECK-ARM: cmn     r0, #65536
; CHECK-T1:  movs    [[CONST:r[0-7]]], #1
; CHECK-T1:  lsls    [[CONST]], [[CONST]], #16
; CHECK-T1:  cmn     r0, [[CONST]]
; CHECK-T2:  cmn.w   r0, #65537
  %b = icmp slt i32 %a, -65536
  br i1 %b, label %true, label %false

true:
  ret i32 1

false:
  ret i32 2
}
