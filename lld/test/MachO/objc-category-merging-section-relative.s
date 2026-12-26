# REQUIRES: x86

## On x86-64, Clang emits section-relative relocations for category names,
## selectors, and type encodings. These categories should still merge.
# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos -o %t/base.o %t/base.s
# RUN: %lld -dylib -o %t/base.dylib %t/base.o -lobjc
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-macos -o %t/categories.o %t/categories.s
# RUN: %lld -dylib -objc_category_merging -o %t/merged.dylib %t/base.dylib %t/categories.o
# RUN: llvm-objdump --macho --objc-meta-data %t/merged.dylib | FileCheck %s

# CHECK-LABEL: Contents of (__DATA_CONST,__objc_catlist) section
# CHECK-NEXT: __OBJC_$_CATEGORY_Foo(A|B)
# CHECK-NEXT: name {{.*}} A|B{{$}}
# CHECK: instanceMethods
# CHECK: count 2
# CHECK: name {{.*}} methodB
# CHECK-NEXT: types {{.*}} v16@0:8
# CHECK-NEXT: imp {{.*}} -[Foo(B) methodB]
# CHECK: name {{.*}} methodA
# CHECK-NEXT: types {{.*}} i16@0:8
# CHECK-NEXT: imp {{.*}} -[Foo(A) methodA]

#--- base.m
__attribute__((objc_root_class))
@interface Foo
@end

@implementation Foo
@end

#--- categories.m
__attribute__((objc_root_class))
@interface Foo
@end

@implementation Foo (A)
- (int)methodA { return 0; }
@end

@implementation Foo (B)
- (void)methodB {}
@end

#--- gen
clang -target x86_64-apple-macos11.0 -O2 -S -fno-verbose-asm -o - base.m
echo '#--- categories.s'
clang -target x86_64-apple-macos11.0 -O2 -S -fno-verbose-asm -o - categories.m
#--- base.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.att_syntax
	.section	__DATA,__objc_data
	.globl	_OBJC_CLASS_$_Foo
	.p2align	3, 0x0
_OBJC_CLASS_$_Foo:
	.quad	_OBJC_METACLASS_$_Foo
	.quad	0
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_CLASS_RO_$_Foo

	.globl	_OBJC_METACLASS_$_Foo
	.p2align	3, 0x0
_OBJC_METACLASS_$_Foo:
	.quad	_OBJC_METACLASS_$_Foo
	.quad	_OBJC_CLASS_$_Foo
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_METACLASS_RO_$_Foo

	.section	__TEXT,__objc_classname,cstring_literals
L_OBJC_CLASS_NAME_:
	.asciz	"Foo"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_METACLASS_RO_$_Foo:
	.long	3
	.long	40
	.long	40
	.space	4
	.quad	0
	.quad	L_OBJC_CLASS_NAME_
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.p2align	3, 0x0
__OBJC_CLASS_RO_$_Foo:
	.long	2
	.long	0
	.long	0
	.space	4
	.quad	0
	.quad	L_OBJC_CLASS_NAME_
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.section	__DATA,__objc_classlist,regular,no_dead_strip
	.p2align	3, 0x0
l_OBJC_LABEL_CLASS_$:
	.quad	_OBJC_CLASS_$_Foo

	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
#--- categories.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.att_syntax
	.p2align	4
"-[Foo(A) methodA]":
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset %rbp, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register %rbp
	xorl	%eax, %eax
	popq	%rbp
	retq
	.cfi_endproc

	.p2align	4
"-[Foo(B) methodB]":
	.cfi_startproc
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset %rbp, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register %rbp
	popq	%rbp
	retq
	.cfi_endproc

	.section	__TEXT,__objc_classname,cstring_literals
L_OBJC_CLASS_NAME_:
	.asciz	"A"

	.section	__TEXT,__objc_methname,cstring_literals
L_OBJC_METH_VAR_NAME_:
	.asciz	"methodA"

	.section	__TEXT,__objc_methtype,cstring_literals
L_OBJC_METH_VAR_TYPE_:
	.asciz	"i16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A:
	.long	24
	.long	1
	.quad	L_OBJC_METH_VAR_NAME_
	.quad	L_OBJC_METH_VAR_TYPE_
	.quad	"-[Foo(A) methodA]"

	.p2align	3, 0x0
__OBJC_$_CATEGORY_Foo_$_A:
	.quad	L_OBJC_CLASS_NAME_
	.quad	_OBJC_CLASS_$_Foo
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	64
	.space	4

	.section	__TEXT,__objc_classname,cstring_literals
L_OBJC_CLASS_NAME_.1:
	.asciz	"B"

	.section	__TEXT,__objc_methname,cstring_literals
L_OBJC_METH_VAR_NAME_.2:
	.asciz	"methodB"

	.section	__TEXT,__objc_methtype,cstring_literals
L_OBJC_METH_VAR_TYPE_.3:
	.asciz	"v16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_B:
	.long	24
	.long	1
	.quad	L_OBJC_METH_VAR_NAME_.2
	.quad	L_OBJC_METH_VAR_TYPE_.3
	.quad	"-[Foo(B) methodB]"

	.p2align	3, 0x0
__OBJC_$_CATEGORY_Foo_$_B:
	.quad	L_OBJC_CLASS_NAME_.1
	.quad	_OBJC_CLASS_$_Foo
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_B
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	64
	.space	4

	.section	__DATA,__objc_catlist,regular,no_dead_strip
	.p2align	3, 0x0
l_OBJC_LABEL_CATEGORY_$:
	.quad	__OBJC_$_CATEGORY_Foo_$_A
	.quad	__OBJC_$_CATEGORY_Foo_$_B

	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
