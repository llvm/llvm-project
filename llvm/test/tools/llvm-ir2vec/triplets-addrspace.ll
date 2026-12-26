; RUN: llvm-ir2vec entities > %t
; RUN: llvm-ir2vec triplets %s >> %t
; RUN: FileCheck %s < %t

define ptr addrspace(3) @f(ptr addrspace(3) %p) {
  %q = getelementptr i8, ptr addrspace(3) %p, i32 4
  ret ptr addrspace(3) %q
}

; CHECK:      GetElementPtr	[[#GEP:]]
; CHECK:      PointerTy_AS3	[[#PTRTY:]]
; CHECK:      Pointer_AS3	[[#PTR:]]
; CHECK:      MAX_RELATION=3
; CHECK-NEXT: [[#GEP]]	[[#PTRTY]]	0
; CHECK-NEXT: [[#GEP]]	[[#PTR]]	2
; CHECK-NEXT: [[#GEP]]	86	3
; CHECK-NEXT: [[#GEP]]	0	1
; CHECK-NEXT: 0	72	0
; CHECK-NEXT: 0	[[#PTR]]	2
