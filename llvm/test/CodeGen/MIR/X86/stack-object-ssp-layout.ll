; RUN: llc -mtriple=x86_64 -stop-after=finalize-isel -simplify-mir -o - %s | FileCheck %s

; Check the ssp-layout printed for protected stack objects.

declare void @use(ptr)

; CHECK-LABEL: name: test
; CHECK: stack:
; CHECK-NEXT: - { id: 0, name: StackGuardSlot, size: 8, alignment: 8 }
; CHECK-NEXT: - { id: 1, name: large, size: 32, alignment: 1, ssp-layout: large-array }
; CHECK-NEXT: - { id: 2, name: small, size: 4, alignment: 1, ssp-layout: small-array }
; CHECK-NEXT: - { id: 3, name: addr, size: 8, alignment: 8, ssp-layout: addr-of }
define void @test() nounwind sspstrong {
  %large = alloca [32 x i8]
  %small = alloca [4 x i8]
  %addr = alloca i64
  call void @use(ptr %large)
  call void @use(ptr %small)
  call void @use(ptr %addr)
  ret void
}
