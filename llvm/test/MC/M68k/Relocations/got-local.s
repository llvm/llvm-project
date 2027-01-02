; RUN: llvm-mc -triple m68k -mcpu=M68000 -filetype=obj %s -o - \
; RUN:   | llvm-readobj -r - | FileCheck %s

; The relocation for a GOT entry names the symbol, also if it is a local one.

; CHECK:      Section {{.*}} .rela.text {
; CHECK-NEXT:   0x2 R_68K_GOTPCREL16 s 0x0
; CHECK-NEXT:   0x6 R_68K_GOTOFF16 s 0x0
; CHECK-NEXT:   0xB R_68K_GOTOFF8 s 0x0
; CHECK-NEXT: }
	.text
	lea	(s@GOTPCREL,%pc), %a0
	move.l	(s@GOTOFF,%a5), %d0
	move.l	(s@GOTOFF,%a5,%d0), %d0
	.data
	.long	111
s:
	.long	222
