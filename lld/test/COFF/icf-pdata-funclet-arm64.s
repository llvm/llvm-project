# REQUIRES: aarch64
# RUN: llvm-mc %s -triple=aarch64-windows-msvc -filetype=obj -o %t.obj
# RUN: lld-link %t.obj -machine:arm64 -dll -noentry -out:%t.dll
# RUN: llvm-readobj --coff-exports --unwind %t.dll | FileCheck %s

# ARM64 version of icf-pdata-funclet.s. MSVC always uses __CxxFrameHandler3 on
# ARM64, so the .xdata of a catch funclet refers to the parent's $cppxdata, and
# catch_a and catch_b must not be folded. dtor_c and dtor_d have identical code
# and packed unwind data in .pdata instead of .xdata, so they are folded along
# with their .pdata.

# CHECK:      UnwindInformation [
# CHECK:        Function: 0x180001024
# CHECK:        Function: 0x180001040
# CHECK:        Function: 0x18000105C
# CHECK-NOT:    Function:

# CHECK:      Name: catch_a
# CHECK-NEXT: RVA: 0x1024
# CHECK:      Name: catch_b
# CHECK-NEXT: RVA: 0x1040
# CHECK:      Name: dtor_c
# CHECK-NEXT: RVA: 0x105C
# CHECK:      Name: dtor_d
# CHECK-NEXT: RVA: 0x105C

	.text
__CxxFrameHandler3:
_CxxThrowException:
delete_node:
destroy:
	ret

	.section	.text$mn,"xr",discard,parent_a
	.globl	parent_a
	.p2align	2
parent_a:
	mov	w0, #1
	ret

	.section	.text$x,"xr",associative,parent_a
	.globl	catch_a
	.p2align	2
catch_a:
	stp	x29, x30, [sp, #-16]!
	ldr	x0, [x29, #16]
	bl	delete_node
	mov	w1, #0
	mov	w0, #0
	bl	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_a
	.p2align	2
unwind_catch_a:
	.long	0x08100007
	.long	0xe3e3e481
	.long	__CxxFrameHandler3@IMGREL
	.long	cppxdata_a@IMGREL

	.section	.rdata,"dr",associative,parent_a
	.p2align	2
cppxdata_a:
	.long	0x19930522
	.long	parent_a@IMGREL

	.section	.pdata,"dr",associative,parent_a
	.p2align	2
	.long	catch_a@IMGREL
	.long	unwind_catch_a@IMGREL

	.section	.text$mn,"xr",discard,parent_b
	.globl	parent_b
	.p2align	2
parent_b:
	mov	w0, #2
	ret

	.section	.text$x,"xr",associative,parent_b
	.globl	catch_b
	.p2align	2
catch_b:
	stp	x29, x30, [sp, #-16]!
	ldr	x0, [x29, #16]
	bl	delete_node
	mov	w1, #0
	mov	w0, #0
	bl	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_b
	.p2align	2
unwind_catch_b:
	.long	0x08100007
	.long	0xe3e3e481
	.long	__CxxFrameHandler3@IMGREL
	.long	cppxdata_b@IMGREL

	.section	.rdata,"dr",associative,parent_b
	.p2align	2
cppxdata_b:
	.long	0x19930522
	.long	parent_b@IMGREL

	.section	.pdata,"dr",associative,parent_b
	.p2align	2
	.long	catch_b@IMGREL
	.long	unwind_catch_b@IMGREL

	.section	.text$mn,"xr",discard,parent_c
	.globl	parent_c
	.p2align	2
parent_c:
	mov	w0, #3
	ret

	.section	.text$x,"xr",associative,parent_c
	.globl	dtor_c
	.p2align	2
dtor_c:
	stp	x29, x30, [sp, #-16]!
	mov	x29, sp
	ldr	x0, [x1, #16]
	bl	destroy
	ldp	x29, x30, [sp], #16
	ret

	.section	.pdata,"dr",associative,parent_c
	.p2align	2
	.long	dtor_c@IMGREL
	.long	0x00e00019

	.section	.text$mn,"xr",discard,parent_d
	.globl	parent_d
	.p2align	2
parent_d:
	mov	w0, #4
	ret

	.section	.text$x,"xr",associative,parent_d
	.globl	dtor_d
	.p2align	2
dtor_d:
	stp	x29, x30, [sp, #-16]!
	mov	x29, sp
	ldr	x0, [x1, #16]
	bl	destroy
	ldp	x29, x30, [sp], #16
	ret

	.section	.pdata,"dr",associative,parent_d
	.p2align	2
	.long	dtor_d@IMGREL
	.long	0x00e00019

	.section	.drectve,"yn"
	.ascii	" -export:parent_a -export:parent_b -export:parent_c -export:parent_d"
	.ascii	" -export:catch_a -export:catch_b -export:dtor_c -export:dtor_d"
