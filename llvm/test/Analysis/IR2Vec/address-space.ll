; RUN: opt -passes='print<ir2vec>' -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_arg_vocab.json %s 2>&1 | FileCheck %s --check-prefix=ARG
; RUN: opt -passes='print<ir2vec>' -ir2vec-kind=flow-aware -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_arg_vocab.json %s 2>&1 | FileCheck %s --check-prefix=ARG
; RUN: opt -passes='print<ir2vec>' -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_type_vocab.json %s 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: opt -passes='print<ir2vec>' -ir2vec-kind=flow-aware -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_type_vocab.json %s 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: opt -passes='print<ir2vec-vocab>' -disable-output -ir2vec-vocab-path=%S/Inputs/dummy_3D_nonzero_type_vocab.json %s 2>&1 | FileCheck %s --check-prefix=VOCAB

; Address spaces without an entry, and those above 15, fall back to PointerTy
; and Pointer.

define void @f(ptr %flat, ptr addrspace(1) %global, ptr addrspace(3) %lds, ptr addrspace(5) %private, ptr addrspace(16) %as16) {
  %a = load i32, ptr %flat
  %b = load i32, ptr addrspace(1) %global
  %c = load i32, ptr addrspace(3) %lds
  %d = load i32, ptr addrspace(5) %private
  %e = load i32, ptr addrspace(16) %as16
  %g = addrspacecast ptr %flat to ptr addrspace(1)
  %l = addrspacecast ptr %flat to ptr addrspace(3)
  %p = addrspacecast ptr %flat to ptr addrspace(5)
  %x = addrspacecast ptr %flat to ptr addrspace(16)
  ret void
}

; ARG:      Instruction:   %a = load i32, ptr %flat, align 4 [ 0.80  1.00  1.20 ]
; ARG-NEXT: Instruction:   %b = load i32, ptr addrspace(1) %global, align 4 [ 6.00  8.00  10.00 ]
; ARG-NEXT: Instruction:   %c = load i32, ptr addrspace(3) %lds, align 4 [ 12.00  14.00  16.00 ]
; ARG-NEXT: Instruction:   %d = load i32, ptr addrspace(5) %private, align 4 [ 0.80  1.00  1.20 ]
; ARG-NEXT: Instruction:   %e = load i32, ptr addrspace(16) %as16, align 4 [ 0.80  1.00  1.20 ]

; TYPE:      Instruction:   %g = addrspacecast ptr %flat to ptr addrspace(1) [ 20.00  20.50  21.00 ]
; TYPE-NEXT: Instruction:   %l = addrspacecast ptr %flat to ptr addrspace(3) [ 25.00  25.50  26.00 ]
; TYPE-NEXT: Instruction:   %p = addrspacecast ptr %flat to ptr addrspace(5) [ 12.50  13.00  13.50 ]
; TYPE-NEXT: Instruction:   %x = addrspacecast ptr %flat to ptr addrspace(16) [ 12.50  13.00  13.50 ]

; VOCAB:      Key: ICMP_sle:
; VOCAB-NEXT: Key: PointerTy_AS1:  [ 20.00  20.50  21.00 ]
; VOCAB-NEXT: Key: PointerTy_AS3:  [ 25.00  25.50  26.00 ]
; VOCAB-NOT:  Key:
