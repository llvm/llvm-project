// RUN: llvm-mc -triple=mipsel-windows-gnu -filetype=obj %s | llvm-readobj -r - | FileCheck %s --check-prefix=OBJ

	.text
	.globl	tls_reloc_test
tls_reloc_test:
	lui	$2, %secrel_hi(foo)
	addiu	$2, $2, %secrel_lo(foo)

// OBJ:      Format: COFF-MIPS
// OBJ:      Relocations [
// OBJ-NEXT:   Section (1) .text {
// OBJ-NEXT:     0x0 IMAGE_REL_MIPS_SECRELHI foo
// OBJ-NEXT:     0x0 IMAGE_REL_MIPS_PAIR .text
// OBJ-NEXT:     0x4 IMAGE_REL_MIPS_SECRELLO foo
// OBJ-NEXT:   }
// OBJ-NEXT: ]
