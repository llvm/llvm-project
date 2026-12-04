; RUN: llc -mtriple=sparc -mcpu=v7 < %s | FileCheck %s
; RUN: llc -mtriple=sparc -mcpu=v8 < %s | FileCheck %s
; RUN: llc -mtriple=sparc -mcpu=leon3 < %s | FileCheck %s
; RUN: llc -mtriple=sparc -mcpu=v9 < %s | FileCheck %s
; RUN: llc -mtriple=sparcv9 < %s | FileCheck %s

;; A fence for a single thread, such as atomic_signal_fence, is only a
;; compiler barrier, as in GCC.

; CHECK-LABEL: acquire:
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         !MEMBARRIER
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         .size acquire
define void @acquire() {
  fence syncscope("singlethread") acquire
  ret void
}

; CHECK-LABEL: release:
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         !MEMBARRIER
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         .size release
define void @release() {
  fence syncscope("singlethread") release
  ret void
}

; CHECK-LABEL: acq_rel:
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         !MEMBARRIER
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         .size acq_rel
define void @acq_rel() {
  fence syncscope("singlethread") acq_rel
  ret void
}

; CHECK-LABEL: seq_cst:
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         !MEMBARRIER
; CHECK-NOT:     {{stbar|ldstub|membar}}
; CHECK:         .size seq_cst
define void @seq_cst() {
  fence syncscope("singlethread") seq_cst
  ret void
}
