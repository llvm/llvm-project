# REQUIRES: x86

# RUN: llvm-mc -triple=i686-windows-gnu %s -filetype=obj -o %t.obj
# RUN: lld-link -lldmingw -lldmap:%t.map -out:%t.exe -opt:ref -entry:main %t.obj -verbose 2>&1 | FileCheck %s
# RUN: FileCheck %s --check-prefix=MAP --input-file=%t.map
# RUN: lld-link -safeseh:no -lldmap:%t.map -out:%t.exe -opt:ref -entry:main %t.obj -verbose 2>&1 | FileCheck %s
# RUN: FileCheck %s --check-prefix=MAP --input-file=%t.map

## Neither an FDE for an unused function nor an unreferenced symbol with
## a well-known personality name should keep a COMDAT alive.
# CHECK-DAG: Discarded _unused
# CHECK-DAG: Discarded ___gcc_personality_v0

# MAP: In Symbol
# MAP: gc-dwarf-eh.s.tmp.obj:(.text)
# MAP-DAG: {{ ___gxx_personality_v0$}}
# MAP-DAG: {{ _custom_personality$}}
# MAP-DAG: {{ _lsda$}}

	.def	_main; .scl	2; .type	32; .endef
	.section	.text,"xr",one_only,_main
	.globl	_main
_main:
	.cfi_startproc
	.cfi_personality 0, ___gxx_personality_v0
	call	_foo
	xorl	%eax, %eax
	ret
	.cfi_endproc

	.def	___gxx_personality_v0; .scl	2; .type	32; .endef
	.section	.text,"xr",one_only,___gxx_personality_v0
	.globl	___gxx_personality_v0
___gxx_personality_v0:
	ret

	.def	_unused; .scl	2; .type	32; .endef
	.section	.text,"xr",one_only,_unused
	.globl	_unused
_unused:
	.cfi_startproc
	.cfi_personality 0, ___gxx_personality_v0
	ret
	.cfi_endproc

	.section	.text,"xr",one_only,_foo
	.globl	_foo
_foo:
	.cfi_startproc
	.cfi_personality 0, _custom_personality
	.cfi_lsda 0, _lsda
	ret
	.cfi_endproc

	.section	.text,"xr",one_only,_custom_personality
	.globl	_custom_personality
_custom_personality:
	ret

	.section	.rdata,"dr",one_only,_lsda
	.globl	_lsda
_lsda:
	.byte	0

	.section	.text,"xr",one_only,___gcc_personality_v0
	.globl	___gcc_personality_v0
___gcc_personality_v0:
	ret
