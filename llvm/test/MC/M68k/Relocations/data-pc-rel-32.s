; RUN: llvm-mc -triple m68k -mcpu=M68020 -filetype=obj %s -o %t
; RUN: llvm-readobj -r %t | FileCheck -check-prefix=RELOC %s
; RUN: llvm-objdump -d --mcpu=M68020 %t | FileCheck %s

; The base displacement counts from the extension word, 2 bytes before it.

; RELOC: 0x4 R_68K_PC32 far 0x2
	lea	(far,%pc,%d1), %a0

; CHECK: 41 fb 19 30 00 00 00 08
	lea	(near,%pc,%d1), %a0
	nop
near:
	nop
