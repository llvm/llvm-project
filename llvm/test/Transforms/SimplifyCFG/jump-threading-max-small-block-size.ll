; RUN: opt -passes=simplifycfg -S < %s | FileCheck %s --check-prefix=THREAD
; RUN: opt -passes=simplifycfg -simplifycfg-max-small-block-size=1 -S < %s | FileCheck %s --check-prefix=THREAD
; RUN: opt -passes=simplifycfg -simplifycfg-max-small-block-size 0 -S < %s | FileCheck %s --check-prefix=KEEP

; The join contains one store in addition to the branch. Threading the
; known edge duplicates that store and eliminates the second conditional.
define void @thread(i1 %c, ptr %p) {
; THREAD-LABEL: @thread(
; THREAD:       br i1 %c,
; THREAD:       store volatile i32 1,
; THREAD-NOT:   br i1
; THREAD:       store volatile i32 1,
;
; KEEP-LABEL: @thread(
; KEEP:       br i1 %c,
; KEEP:       store volatile i32 1,
; KEEP-NEXT:  br i1 %c,
entry:
  br i1 %c, label %join, label %other

other:
  store volatile i32 0, ptr %p
  br label %join

join:
  store volatile i32 1, ptr %p
  br i1 %c, label %yes, label %no

yes:
  store volatile i32 2, ptr %p
  ret void

no:
  store volatile i32 3, ptr %p
  ret void
}
