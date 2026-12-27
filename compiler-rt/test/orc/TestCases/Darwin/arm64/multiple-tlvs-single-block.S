// Test that multiple TLVs in one block are handled correctly.
//
// If .subsections_via_symbols is omitted then the __thread_vars section will
// contain one block with multiple TLV records in it. Check that MachOPlatform
// handles this correctly.
//
// Testcase derived from the following C code, with .subsections_via_symbols
// removed from the resulting assembly:
//
//     __thread int x = 42;
//     __thread int y = 0;
//
//     int main(int argc, char *argv[]) {
//      return x + y - 42;
//     }
//
// To pass, the JIT must correctly initialize one non-zero TLV and one
// zero-init TLV, both of whose descriptors are in the same block.
//
// RUN: %clang -c -o %t %s
// RUN: %llvm_jitlink %t

	.build_version macos, 27, 0	sdk_version 27, 0
	.section	__TEXT,__text,regular,pure_instructions
	.globl	_main
	.p2align	2
_main:
	.cfi_startproc

	stp	x29, x30, [sp, #-16]!
	mov	x29, sp
	.cfi_def_cfa w29, 16
	.cfi_offset w30, -8
	.cfi_offset w29, -16
Lloh0:
	adrp	x0, _x@TLVPPAGE
Lloh1:
	ldr	x0, [x0, _x@TLVPPAGEOFF]
	ldr	x8, [x0]
	blr	x8
	ldr	w8, [x0]
Lloh2:
	adrp	x0, _y@TLVPPAGE
Lloh3:
	ldr	x0, [x0, _y@TLVPPAGEOFF]
	ldr	x9, [x0]
	blr	x9
	ldr	w9, [x0]
	add	w8, w8, w9
	sub	w0, w8, #42
	ldp	x29, x30, [sp], #16
	ret
	.loh AdrpLdr	Lloh2, Lloh3
	.loh AdrpLdr	Lloh0, Lloh1
	.cfi_endproc

	.section	__DATA,__thread_data,thread_local_regular
	.p2align	2, 0x0
_x$tlv$init:
	.long	42

	.section	__DATA,__thread_vars,thread_local_variables
	.globl	_x
_x:
	.quad	__tlv_bootstrap
	.quad	0
	.quad	_x$tlv$init

.tbss _y$tlv$init, 4, 2

	.globl	_y
_y:
	.quad	__tlv_bootstrap
	.quad	0
	.quad	_y$tlv$init
