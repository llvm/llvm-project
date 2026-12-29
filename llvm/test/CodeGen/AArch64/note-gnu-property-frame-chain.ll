; RUN: rm -rf %t && split-file %s %t && cd %t

;; Cases that SHOULD emit GNU_PROPERTY_1_FRAME_CHAIN.
; RUN: llc -mtriple=aarch64-linux fp-all.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC
; RUN: llc -mtriple=aarch64-linux fp-non-leaf.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC
; RUN: llc -mtriple=aarch64-linux fp-reserved.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC
; RUN: llc -mtriple=aarch64-linux data-only.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC
; RUN: llc -mtriple=aarch64-linux inline-asm-ok.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC

; RUN: llc -mtriple=aarch64-linux fp-non-leaf-no-reserve-call.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC

;; Verify "non-leaf" leaves leaf functions frameless while still emitting frame-chain.
; RUN: llc -mtriple=aarch64-linux fp-non-leaf.ll -o - | FileCheck %s --check-prefix=ASM-NON-LEAF

;; Non-ELF targets (Mach-O) must not emit .note.gnu.property.
; RUN: llc -mtriple=aarch64-apple-darwin fp-all.ll -o - | FileCheck %s --check-prefix=DARWIN

;; Cases that SHOULD NOT emit .note.gnu.property at all.
; RUN: llc -mtriple=aarch64-linux fp-none.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux fp-non-leaf-no-reserve.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux mixed.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux naked.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux inline-asm-clobber-fp.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux module-asm.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux inline-asm-input-fp.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux write-register-fp.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux ghccc-clobber-fp.ll -filetype=obj -o - | llvm-readelf --notes - | count 0
; RUN: llc -mtriple=aarch64-linux swiftasync-fp.ll -filetype=obj -o - | llvm-readelf --notes - | count 0

;; Combined with BTI/PAC: verify ascending pr_type order (0xb0000000 before 0xc0000000)
;; in both assembly output and decoded ELF notes.
; RUN: llc -mtriple=aarch64-linux combined-bti-pac.ll -o - | FileCheck %s --check-prefix=ASM-COMBINED
; RUN: llc -mtriple=aarch64-linux combined-bti-pac.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=OBJ-COMBINED

;; AArch64 ILP32 (ELF32): verify 4-byte alignment and 12-byte property stride (no trailing pad).
; RUN: llc -mtriple=aarch64-linux-gnu_ilp32 fp-non-leaf.ll -o - | FileCheck %s --check-prefix=ASM-ILP32
; RUN: llc -mtriple=aarch64-linux-gnu_ilp32 fp-non-leaf.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=FC-ILP32
; RUN: llc -mtriple=aarch64-linux-gnu_ilp32 combined-bti-pac.ll -filetype=obj -o - | llvm-readelf --notes - | FileCheck %s --check-prefix=OBJ-COMBINED-ILP32

; FC:      Displaying notes found in: .note.gnu.property
; FC-NEXT:   Owner                 Data size       Description
; FC-NEXT:   GNU                   0x00000010      NT_GNU_PROPERTY_TYPE_0 (property note)
; FC-NEXT:     Properties:  generic feature: frame-chain

; ASM-COMBINED:      .section .note.gnu.property,"a",@note
; ASM-COMBINED-NEXT: .p2align 3, 0x0
; ASM-COMBINED-NEXT: .word 4
; ASM-COMBINED-NEXT: .word 32
; ASM-COMBINED-NEXT: .word 5
; ASM-COMBINED-NEXT: .asciz "GNU"
;; 2952790016 = 0xb0000000 = GNU_PROPERTY_1_AND
; ASM-COMBINED-NEXT: .word 2952790016
; ASM-COMBINED-NEXT: .word 4
; ASM-COMBINED-NEXT: .word 1
; ASM-COMBINED-NEXT: .word 0
;; 3221225472 = 0xc0000000 = GNU_PROPERTY_AARCH64_FEATURE_1_AND
; ASM-COMBINED-NEXT: .word 3221225472
; ASM-COMBINED-NEXT: .word 4
; ASM-COMBINED-NEXT: .word 3
; ASM-COMBINED-NEXT: .word 0

; OBJ-COMBINED:      Displaying notes found in: .note.gnu.property
; OBJ-COMBINED-NEXT:   Owner                 Data size       Description
; OBJ-COMBINED-NEXT:   GNU                   0x00000020      NT_GNU_PROPERTY_TYPE_0 (property note)
; OBJ-COMBINED-NEXT:     Properties:  generic feature: frame-chain
; OBJ-COMBINED-NEXT:     aarch64 feature: BTI, PAC

; ASM-NON-LEAF-LABEL: f:
; ASM-NON-LEAF-NOT:   stp x29, x30
; ASM-NON-LEAF:       ret
; ASM-NON-LEAF:       .section .note.gnu.property,"a",@note
; ASM-NON-LEAF:       .word 2952790016
; ASM-NON-LEAF-NEXT:  .word 4
; ASM-NON-LEAF-NEXT:  .word 1

; DARWIN-LABEL: _f:
; DARWIN-NOT:   note.gnu.property

; ASM-ILP32:      .section .note.gnu.property,"a",@note
; ASM-ILP32-NEXT: .p2align 2, 0x0
; ASM-ILP32-NEXT: .word 4
; ASM-ILP32-NEXT: .word 12
; ASM-ILP32-NEXT: .word 5
; ASM-ILP32-NEXT: .asciz "GNU"
; ASM-ILP32-NEXT: .word 2952790016
; ASM-ILP32-NEXT: .word 4
; ASM-ILP32-NEXT: .word 1
; ASM-ILP32-NOT:  .word

; FC-ILP32:      Displaying notes found in: .note.gnu.property
; FC-ILP32-NEXT:   Owner                 Data size       Description
; FC-ILP32-NEXT:   GNU                   0x0000000c      NT_GNU_PROPERTY_TYPE_0 (property note)
; FC-ILP32-NEXT:     Properties:  generic feature: frame-chain

; OBJ-COMBINED-ILP32:      Displaying notes found in: .note.gnu.property
; OBJ-COMBINED-ILP32-NEXT:   Owner                 Data size       Description
; OBJ-COMBINED-ILP32-NEXT:   GNU                   0x00000018      NT_GNU_PROPERTY_TYPE_0 (property note)
; OBJ-COMBINED-ILP32-NEXT:     Properties:  generic feature: frame-chain
; OBJ-COMBINED-ILP32-NEXT:     aarch64 feature: BTI, PAC

;--- fp-all.ll
define void @f() "frame-pointer"="all" {
  ret void
}

;--- fp-non-leaf.ll
define void @f() "frame-pointer"="non-leaf" {
  ret void
}

;--- fp-reserved.ll
define void @f() "frame-pointer"="reserved" {
  ret void
}

;--- data-only.ll
@x = global i32 42

;--- inline-asm-ok.ll
define void @f() "frame-pointer"="non-leaf" {
  call void asm sideeffect "nop", "~{memory}"()
  ret void
}

;--- fp-none.ll
define void @f() "frame-pointer"="none" {
  ret void
}

;--- fp-non-leaf-no-reserve.ll
;; Leaf function under non-leaf-no-reserve does not reserve x29.
define void @leaf() "frame-pointer"="non-leaf-no-reserve" {
  ret void
}

;--- mixed.ll
define void @good() "frame-pointer"="all" {
  ret void
}
define void @bad() "frame-pointer"="none" {
  ret void
}

;--- naked.ll
define void @f() naked "frame-pointer"="all" {
  call void asm sideeffect "ret", ""()
  unreachable
}

;--- inline-asm-clobber-fp.ll
define void @f() "frame-pointer"="all" {
  call void asm sideeffect "nop", "~{x29}"()
  ret void
}

;--- module-asm.ll
module asm "nop"
define void @f() "frame-pointer"="all" {
  ret void
}

;--- combined-bti-pac.ll
define void @f() "frame-pointer"="non-leaf" {
  ret void
}

!llvm.module.flags = !{!0, !1, !2, !3}
!0 = !{i32 8, !"branch-target-enforcement", i32 1}
!1 = !{i32 8, !"sign-return-address", i32 1}
!2 = !{i32 8, !"sign-return-address-all", i32 0}
!3 = !{i32 8, !"sign-return-address-with-bkey", i32 0}

;--- fp-non-leaf-no-reserve-call.ll
;; Non-leaf function under non-leaf-no-reserve sets up a frame record and reserves x29.
declare void @callee()
define void @nonleaf() "frame-pointer"="non-leaf-no-reserve" {
  call void @callee()
  ret void
}

;--- inline-asm-input-fp.ll
;; Local register variable bound to x29 writes x29 via a normal move before inline asm.
define void @f(i64 %v) "frame-pointer"="non-leaf" {
  call void asm sideeffect "", "{x29}"(i64 %v)
  ret void
}

;--- write-register-fp.ll
declare void @llvm.write_register.i64(metadata, i64)
define void @f(i64 %v) "frame-pointer"="all" {
  call void @llvm.write_register.i64(metadata !0, i64 %v)
  ret void
}
!0 = !{!"x29"}

;--- ghccc-clobber-fp.ll
;; ghccc uses a NoRegs regmask that clobbers x29 without a frame record in a reserved caller.
declare ghccc void @ghc_callee()
define void @f() "frame-pointer"="reserved" {
  call ghccc void @ghc_callee()
  ret void
}

;--- swiftasync-fp.ll
;; Swift async functions tag bit 60 of the saved FP in the frame record.
define swifttailcc void @f(ptr swiftasync %ctx) "frame-pointer"="all" {
  ret void
}
