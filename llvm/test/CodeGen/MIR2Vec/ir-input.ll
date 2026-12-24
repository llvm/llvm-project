; REQUIRES: x86-registered-target
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -print-mir2vec -mir2vec-vocab-path=%S/Inputs/mir2vec_dummy_3D_vocab.json %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FULL
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -stop-after=finalize-isel -print-mir2vec -mir2vec-vocab-path=%S/Inputs/mir2vec_dummy_3D_vocab.json %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ISEL
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -enable-new-pm -print-mir2vec -mir2vec-vocab-path=%S/Inputs/mir2vec_dummy_3D_vocab.json %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FULL
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -stop-after=finalize-isel -enable-new-pm -print-mir2vec -mir2vec-vocab-path=%S/Inputs/mir2vec_dummy_3D_vocab.json %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ISEL
; RUN: echo 'declare void @g()' | llc -mtriple=x86_64-unknown-linux-gnu -enable-new-pm -print-mir2vec -print-mir2vec-vocab -o /dev/null 2>&1 | count 0

; FULL:      MIR2Vec embeddings for machine function f:
; FULL-NEXT: Machine Function vector:  [ 1.00  1.10  1.20 ]
; FULL:      Machine instruction: RET64
; FULL-NEXT:  [ 1.00  1.10  1.20 ]

; ISEL:      MIR2Vec embeddings for machine function f:
; ISEL-NEXT: Machine Function vector:  [ 1.10  1.20  1.30 ]
; ISEL:      Machine instruction: RET 0
; ISEL-NEXT:  [ 1.10  1.20  1.30 ]

define void @f() {
  ret void
}
