; RUN: llc -mtriple=mipsel-windows-gnu -filetype=asm < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=mipsel-windows-gnu -filetype=obj < %s | llvm-readobj -r - | FileCheck %s --check-prefix=OBJ

@foo = thread_local global i32 0

define ptr @test_basic_tls() {
; ASM-LABEL: test_basic_tls:
; ASM:       lui   $[[IDX_HI:[0-9]+]], %hi(_tls_index)
; ASM-NEXT:  addiu $[[IDX_LO:[0-9]+]], $[[IDX_HI]], %lo(_tls_index)
; ASM-NEXT:  lw    $[[IDX:[0-9]+]], 0($[[IDX_LO]])
; ASM-NEXT:  sll   $[[SLOT:[0-9]+]], $[[IDX]], 2
; ASM-NEXT:  lui   $[[PCR_HI:[0-9]+]], 32767
; ASM-NEXT:  ori   $[[PCR:[0-9]+]], $[[PCR_HI]], 61488
; ASM-NEXT:  lw    $[[TEB:[0-9]+]], 0($[[PCR]])
; ASM-NEXT:  lw    $[[TLSARRAY:[0-9]+]], 44($[[TEB]])
; ASM-NEXT:  addu  $[[BASE_PTR:[0-9]+]], $[[TLSARRAY]], $[[SLOT]]
; ASM-NEXT:  lw    $[[TLS_BASE:[0-9]+]], 0($[[BASE_PTR]])
; ASM-NEXT:  lui   $[[OFF_HI:[0-9]+]], %secrel_hi(foo)
; ASM-NEXT:  addiu $[[OFF:[0-9]+]], $[[OFF_HI]], %secrel_lo(foo)
; ASM-NEXT:  jr    $ra
; ASM-NEXT:  addu  $2, $[[TLS_BASE]], $[[OFF]]
  %1 = call ptr @llvm.threadlocal.address.p0(ptr @foo)
  ret ptr %1
}

; OBJ:      Format: COFF-MIPS
; OBJ:      Relocations [
; OBJ-NEXT:   Section (1) .text {
; OBJ-NEXT:     0x0 IMAGE_REL_MIPS_REFHI _tls_index
; OBJ-NEXT:     0x0 IMAGE_REL_MIPS_PAIR .text
; OBJ-NEXT:     0x4 IMAGE_REL_MIPS_REFLO _tls_index
; OBJ-NEXT:     0x28 IMAGE_REL_MIPS_SECRELHI foo
; OBJ-NEXT:     0x28 IMAGE_REL_MIPS_PAIR .text
; OBJ-NEXT:     0x2C IMAGE_REL_MIPS_SECRELLO foo
; OBJ-NEXT:   }
; OBJ-NEXT: ]
