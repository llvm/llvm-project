; RUN: llc -mtriple=riscv32 -mattr=+zilsd,+zilsd-word-align -O3 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --check-prefix=WORDALIGN
; RUN: llc -mtriple=riscv32 -mattr=+zilsd -O3 \
; RUN:   -verify-machineinstrs < %s | FileCheck %s --check-prefix=DEFAULT

; Two adjacent stores of the same value, where each stored value has its own
; virtual register (%1 = COPY %0). RISCVPreAllocZilsdOpt pairs them into
; PseudoSD_RV32_OPT %0, %1. The register coalescer then merges %0 and %1, so
; after RA both source operands are the same physical register. That is not an
; even/odd pair, so RISCVLoadStoreOpt must split it into two SWs. This used to
; hit an assertion in splitLdSdIntoTwo.
;
; Pairing requires the first store to be aligned to the Zilsd alignment:
; 4 bytes with +zilsd-word-align, 8 bytes otherwise.
;   - same_value_align4: paired only with WORDALIGN.
;   - same_value_align8: paired with both WORDALIGN and DEFAULT.
; -verify-machineinstrs checks that the split SWs have valid kill flags.

+define void @same_value_align4(ptr %p) {
; WORDALIGN-LABEL: same_value_align4:
; WORDALIGN:       li [[R:a[0-9]+]], 1
; WORDALIGN-NEXT:  sw [[R]], 40(a0)
; WORDALIGN-NEXT:  sw [[R]], 44(a0)
; WORDALIGN-NEXT:  ret
; DEFAULT-LABEL: same_value_align4:
; DEFAULT:       li [[R:a[0-9]+]], 1
; DEFAULT-NEXT:  sw [[R]], 40(a0)
; DEFAULT-NEXT:  sw [[R]], 44(a0)
; DEFAULT-NEXT:  ret
+entry:
  %a = add i32 0, 1
  %b = add i32 0, 1
  br label %next

next:
  %p0 = getelementptr i8, ptr %p, i32 40
  store i32 %a, ptr %p0, align 4
  %p1 = getelementptr i8, ptr %p, i32 44
  store i32 %b, ptr %p1, align 4
  ret void
}

define void @same_value_align8(ptr %p) {
; WORDALIGN-LABEL: same_value_align8:
; WORDALIGN:       li [[R:a[0-9]+]], 1
; WORDALIGN-NEXT:  sw [[R]], 40(a0)
; WORDALIGN-NEXT:  sw [[R]], 44(a0)
; WORDALIGN-NEXT:  ret
; DEFAULT-LABEL: same_value_align8:
; DEFAULT:       li [[R:a[0-9]+]], 1
; DEFAULT-NEXT:  sw [[R]], 40(a0)
; DEFAULT-NEXT:  sw [[R]], 44(a0)
; DEFAULT-NEXT:  ret
entry:
  %a = add i32 0, 1
  %b = add i32 0, 1
  br label %next
  
next:
  %p0 = getelementptr i8, ptr %p, i32 40
  store i32 %a, ptr %p0, align 8
  %p1 = getelementptr i8, ptr %p, i32 44
  store i32 %b, ptr %p1, align 4
  ret void
}
