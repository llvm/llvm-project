; RUN: opt -passes='print<ir2vec>' -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_arg_vocab.json %s 2>&1 | FileCheck %s
; RUN: opt -passes='print<ir2vec>' -ir2vec-kind=flow-aware -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_arg_vocab.json %s 2>&1 | FileCheck %s
; RUN: opt -passes='print<ir2vec-vocab>' -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_arg_vocab.json %s 2>&1 | FileCheck %s --check-prefix=VOCAB

; Intrinsic callees without an exact base-name entry fall back to Function.

define i32 @plain(i32 %a, i32 %b) {
  %r = call i32 @g(i32 %a, i32 %b)
  ret i32 %r
}

define i32 @smax(i32 %a, i32 %b) {
  %r = call i32 @llvm.smax.i32(i32 %a, i32 %b)
  ret i32 %r
}

define i32 @smin(i32 %a, i32 %b) {
  %r = call i32 @llvm.smin.i32(i32 %a, i32 %b)
  ret i32 %r
}

define i32 @tid() {
  %r = call i32 @llvm.amdgcn.workitem.id.x()
  ret i32 %r
}

define i32 @gid() {
  %r = call i32 @llvm.amdgcn.workgroup.id.x()
  ret i32 %r
}

declare i32 @g(i32, i32)

; CHECK-LABEL: IR2Vec embeddings for function plain:
; CHECK:       Instruction:   %r = call i32 @g(i32 %a, i32 %b) [ 4.20  4.80  5.40 ]
; CHECK-LABEL: IR2Vec embeddings for function smax:
; CHECK:       Instruction:   %r = call i32 @llvm.smax.i32(i32 %a, i32 %b) [ 14.00  16.40  18.80 ]
; CHECK-LABEL: IR2Vec embeddings for function smin:
; CHECK:       Instruction:   %r = call i32 @llvm.smin.i32(i32 %a, i32 %b) [ 4.20  4.80  5.40 ]
; CHECK-LABEL: IR2Vec embeddings for function tid:
; CHECK:       Instruction:   %r = call i32 @llvm.amdgcn.workitem.id.x() [ 20.00  40.00  60.00 ]
; CHECK-LABEL: IR2Vec embeddings for function gid:
; CHECK:       Instruction:   %r = call i32 @llvm.amdgcn.workgroup.id.x() [ 0.20  0.40  0.60 ]

; VOCAB:      Key: ICMP_sle:
; VOCAB-NEXT: Key: Pointer_AS1:  [ 6.00  8.00  10.00 ]
; VOCAB-NEXT: Key: Pointer_AS3:  [ 12.00  14.00  16.00 ]
; VOCAB-NEXT: Key: llvm.smax:  [ 10.00  12.00  14.00 ]
; VOCAB-NEXT: Key: llvm.amdgcn.workitem.id.x:  [ 20.00  40.00  60.00 ]
; VOCAB-NOT:  Key:
