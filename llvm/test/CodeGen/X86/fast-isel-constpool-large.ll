; RUN: llc < %s -mtriple=x86_64-linux-gnux32 -fast-isel -code-model=large -stop-after=finalize-isel | FileCheck %s --check-prefix=X32
; RUN: llc < %s -mtriple=x86_64-linux-gnux32 -fast-isel -code-model=large -relocation-model=pic -stop-after=finalize-isel | FileCheck %s --check-prefix=X32-PIC
; RUN: llc < %s -mtriple=x86_64-linux-gnu -mattr=-sse -fast-isel -code-model=large -relocation-model=pic -stop-after=finalize-isel | FileCheck %s --check-prefix=X87-PIC

;; x32 addresses need 32-bit base and index registers. The x87 load has
;; implicit operands, which must not be counted when looking up the register
;; classes of the address operands.

define void @f(i1 %c, ptr %p) {
; X32-LABEL: name: f
; X32:         [[ADDR:%[0-9]+]]:gr64 = MOV64ri %const.0
; X32-NEXT:    [[BASE:%[0-9]+]]:gr32 = COPY [[ADDR]].sub_32bit
; X32-NEXT:    MOVSDrm_alt [[BASE]], 1, $noreg, 0, $noreg
;
; X32-PIC-LABEL: name: f
; X32-PIC:         [[GOT:%[0-9]+]]:gr64_nosp = ADD64rr
; X32-PIC:         [[ADDR:%[0-9]+]]:gr64 = MOV64ri target-flags(x86-gotoff) %const.0
; X32-PIC-NEXT:    [[BASE:%[0-9]+]]:gr32 = COPY [[ADDR]].sub_32bit
; X32-PIC-NEXT:    [[INDEX:%[0-9]+]]:gr32_nosp = COPY [[GOT]].sub_32bit
; X32-PIC-NEXT:    MOVSDrm_alt [[BASE]], 1, [[INDEX]], 0, $noreg
;
; X87-PIC-LABEL: name: f
; X87-PIC:         [[INDEX:%[0-9]+]]:gr64_nosp = ADD64rr
; X87-PIC:         [[BASE:%[0-9]+]]:gr64 = MOV64ri target-flags(x86-gotoff) %const.0
; X87-PIC-NEXT:    LD_Fp64m [[BASE]], 1, [[INDEX]], 0, $noreg
entry:
  br i1 %c, label %a, label %b
a:
  br label %b
b:
  %v = phi double [ 1.1, %entry ], [ 2.1, %a ]
  store double %v, ptr %p
  ret void
}
