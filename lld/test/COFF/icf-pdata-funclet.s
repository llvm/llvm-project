# REQUIRES: x86
# RUN: llvm-mc %s -triple=x86_64-windows-msvc -filetype=obj -o %t.obj
# RUN: lld-link %t.obj -dll -noentry -out:%t.dll
# RUN: llvm-readobj --coff-exports --unwind %t.dll | FileCheck %s

# MSVC emits EH funclets into .text$x sections that are associative to the
# parent's .text$mn section, and associates the .pdata and .xdata describing a
# funclet with the parent too. A funclet's .xdata can refer to EH tables that
# differ between functions whose funclets have identical code:
# - With __CxxFrameHandler3, which MSVC uses on ARM64 and on x64 with /d2FH4-
#   or older toolsets such as VS2015, it refers to the parent's $cppxdata.
# - With __CxxFrameHandler4, a funclet that contains a try block has EH tables
#   of its own, which list the types caught by its handlers.
# ICF must not fold such funclets. Otherwise .pdata ends up with several
# entries for the same code, and the C++ runtime may use another function's EH
# tables, for example to pick a catch handler. Clang emits funclets into the
# parent's section, so its output isn't affected.

# All six funclets have identical code. catch_a and catch_b model
# __CxxFrameHandler3 output, and catch_e and catch_f model __CxxFrameHandler4
# funclets whose nested try blocks catch different types. Neither pair may be
# folded. catch_c and catch_d model __CxxFrameHandler4 funclets without a try
# block, whose .xdata has no handler, so they are folded along with their
# .pdata and .xdata.

# CHECK:      UnwindInformation [
# CHECK:        StartAddress: (0x180001025)
# CHECK-NEXT:   EndAddress: (0x180001045)
# CHECK:        StartAddress: (0x180001045)
# CHECK-NEXT:   EndAddress: (0x180001065)
# CHECK:        StartAddress: (0x180001065)
# CHECK-NEXT:   EndAddress: (0x180001085)
# CHECK:        StartAddress: (0x180001085)
# CHECK-NEXT:   EndAddress: (0x1800010A5)
# CHECK:        StartAddress: (0x1800010A5)
# CHECK-NEXT:   EndAddress: (0x1800010C5)
# CHECK-NOT:    StartAddress:

# CHECK:      Name: catch_a
# CHECK-NEXT: RVA: 0x1025
# CHECK:      Name: catch_b
# CHECK-NEXT: RVA: 0x1045
# CHECK:      Name: catch_c
# CHECK-NEXT: RVA: 0x1065
# CHECK:      Name: catch_d
# CHECK-NEXT: RVA: 0x1065
# CHECK:      Name: catch_e
# CHECK-NEXT: RVA: 0x1085
# CHECK:      Name: catch_f
# CHECK-NEXT: RVA: 0x10A5

	.text
__CxxFrameHandler3:
__CxxFrameHandler4:
_CxxThrowException:
delete_node:
	retq

	.section	.rdata,"dr"
type_int:
	.long	0
type_short:
	.long	0

	.section	.text$mn,"xr",discard,parent_a
	.globl	parent_a
parent_a:
	movl	$1, %eax
	retq

	.section	.text$x,"xr",associative,parent_a
	.globl	catch_a
catch_a:
	movq	%rdx, 16(%rsp)
	pushq	%rbp
	subq	$32, %rsp
	movq	%rdx, %rbp
	movq	64(%rbp), %rcx
	callq	delete_node
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	callq	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_a
	.p2align	2
unwind_catch_a:
	.long	0x00020a19
	.long	0x5006320a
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
	.long	catch_a@IMGREL+32
	.long	unwind_catch_a@IMGREL

	.section	.text$mn,"xr",discard,parent_b
	.globl	parent_b
parent_b:
	movl	$2, %eax
	retq

	.section	.text$x,"xr",associative,parent_b
	.globl	catch_b
catch_b:
	movq	%rdx, 16(%rsp)
	pushq	%rbp
	subq	$32, %rsp
	movq	%rdx, %rbp
	movq	64(%rbp), %rcx
	callq	delete_node
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	callq	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_b
	.p2align	2
unwind_catch_b:
	.long	0x00020a19
	.long	0x5006320a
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
	.long	catch_b@IMGREL+32
	.long	unwind_catch_b@IMGREL

	.section	.text$mn,"xr",discard,parent_c
	.globl	parent_c
parent_c:
	movl	$3, %eax
	retq

	.section	.text$x,"xr",associative,parent_c
	.globl	catch_c
catch_c:
	movq	%rdx, 16(%rsp)
	pushq	%rbp
	subq	$32, %rsp
	movq	%rdx, %rbp
	movq	64(%rbp), %rcx
	callq	delete_node
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	callq	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_c
	.p2align	2
unwind_catch_c:
	.long	0x00020a01
	.long	0x5006320a

	.section	.pdata,"dr",associative,parent_c
	.p2align	2
	.long	catch_c@IMGREL
	.long	catch_c@IMGREL+32
	.long	unwind_catch_c@IMGREL

	.section	.text$mn,"xr",discard,parent_d
	.globl	parent_d
parent_d:
	movl	$4, %eax
	retq

	.section	.text$x,"xr",associative,parent_d
	.globl	catch_d
catch_d:
	movq	%rdx, 16(%rsp)
	pushq	%rbp
	subq	$32, %rsp
	movq	%rdx, %rbp
	movq	64(%rbp), %rcx
	callq	delete_node
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	callq	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_d
	.p2align	2
unwind_catch_d:
	.long	0x00020a01
	.long	0x5006320a

	.section	.pdata,"dr",associative,parent_d
	.p2align	2
	.long	catch_d@IMGREL
	.long	catch_d@IMGREL+32
	.long	unwind_catch_d@IMGREL

	.section	.text$mn,"xr",discard,parent_e
	.globl	parent_e
parent_e:
	movl	$5, %eax
	retq

	.section	.text$x,"xr",associative,parent_e
	.globl	catch_e
catch_e:
	movq	%rdx, 16(%rsp)
	pushq	%rbp
	subq	$32, %rsp
	movq	%rdx, %rbp
	movq	64(%rbp), %rcx
	callq	delete_node
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	callq	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_e
	.p2align	2
unwind_catch_e:
	.long	0x00020a19
	.long	0x5006320a
	.long	__CxxFrameHandler4@IMGREL
	.long	cppxdata_catch_e@IMGREL
cppxdata_catch_e:
	.long	0x39
	.long	type_int@IMGREL

	.section	.pdata,"dr",associative,parent_e
	.p2align	2
	.long	catch_e@IMGREL
	.long	catch_e@IMGREL+32
	.long	unwind_catch_e@IMGREL

	.section	.text$mn,"xr",discard,parent_f
	.globl	parent_f
parent_f:
	movl	$6, %eax
	retq

	.section	.text$x,"xr",associative,parent_f
	.globl	catch_f
catch_f:
	movq	%rdx, 16(%rsp)
	pushq	%rbp
	subq	$32, %rsp
	movq	%rdx, %rbp
	movq	64(%rbp), %rcx
	callq	delete_node
	xorl	%edx, %edx
	xorl	%ecx, %ecx
	callq	_CxxThrowException
	nop

	.section	.xdata,"dr",associative,parent_f
	.p2align	2
unwind_catch_f:
	.long	0x00020a19
	.long	0x5006320a
	.long	__CxxFrameHandler4@IMGREL
	.long	cppxdata_catch_f@IMGREL
cppxdata_catch_f:
	.long	0x39
	.long	type_short@IMGREL

	.section	.pdata,"dr",associative,parent_f
	.p2align	2
	.long	catch_f@IMGREL
	.long	catch_f@IMGREL+32
	.long	unwind_catch_f@IMGREL

	.section	.drectve,"yn"
	.ascii	" -export:parent_a -export:parent_b -export:parent_c -export:parent_d"
	.ascii	" -export:parent_e -export:parent_f"
	.ascii	" -export:catch_a -export:catch_b -export:catch_c -export:catch_d"
	.ascii	" -export:catch_e -export:catch_f"
