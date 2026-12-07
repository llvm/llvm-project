# REQUIRES: aarch64
# UNSUPPORTED: target=arm{{.*}}-unknown-linux-gnueabihf
# RUN: rm -rf %t; split-file %s %t && cd %t

## An object file without MH_SUBSECTIONS_VIA_SYMBOLS keeps every section in a
## single input section, so __objc_const holds several method lists. Check that
## the linker does not crash, and leaves such lists in the absolute format.

# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos10.15 -o nosub.o nosub.s
# RUN: llvm-objdump --macho --private-headers nosub.o | FileCheck %s --check-prefix=NOSUB
# NOSUB-NOT: SUBSECTIONS_VIA_SYMBOLS

# RUN: %no-lsystem-lld -arch arm64 -dylib -objc_relative_method_lists nosub.o -o nosub.dylib
# RUN: llvm-objdump --macho --objc-meta-data nosub.dylib | FileCheck %s --check-prefix=ABS
# ABS:     baseMethods
# ABS-NOT: (relative)

## The same input with subsections is still converted.
# RUN: cat nosub.s > sub.s && echo '.subsections_via_symbols' >> sub.s
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos10.15 -o sub.o sub.s
# RUN: %no-lsystem-lld -arch arm64 -dylib -objc_relative_method_lists sub.o -o sub.dylib
# RUN: llvm-objdump --macho --objc-meta-data sub.dylib | FileCheck %s --check-prefix=REL
# REL: entsize 12 (relative)

#--- nosub.s
.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_:
	.asciz	"MyClass"
.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_:
	.asciz	"instance_method_00"
l_OBJC_METH_VAR_NAME_.1:
	.asciz	"class_method_00"
.section	__TEXT,__objc_methtype,cstring_literals
l_OBJC_METH_VAR_TYPE_:
	.asciz	"v16@0:8"
.section	__TEXT,__text,regular,pure_instructions
.p2align	2
"-[MyClass instance_method_00]":
	ret
"+[MyClass class_method_00]":
	ret
.section	__DATA,__objc_const
.p2align	3, 0x0
__OBJC_$_CLASS_METHODS_MyClass:
	.long	24
	.long	1
	.quad	l_OBJC_METH_VAR_NAME_.1
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"+[MyClass class_method_00]"
.p2align	3, 0x0
__OBJC_$_INSTANCE_METHODS_MyClass:
	.long	24
	.long	1
	.quad	l_OBJC_METH_VAR_NAME_
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[MyClass instance_method_00]"
.p2align	3, 0x0
__OBJC_METACLASS_RO_$_MyClass:
	.long	131
	.long	40
	.long	40
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_
	.quad	__OBJC_$_CLASS_METHODS_MyClass
	.quad	0
	.quad	0
	.quad	0
	.quad	0
__OBJC_CLASS_RO_$_MyClass:
	.long	128
	.long	0
	.long	8
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_
	.quad	__OBJC_$_INSTANCE_METHODS_MyClass
	.quad	0
	.quad	0
	.quad	0
	.quad	0
.section	__DATA,__objc_data
.globl	_OBJC_CLASS_$_MyClass
.p2align	3, 0x0
_OBJC_CLASS_$_MyClass:
	.quad	_OBJC_METACLASS_$_MyClass
	.quad	0
	.quad	0
	.quad	0
	.quad	__OBJC_CLASS_RO_$_MyClass
.globl	_OBJC_METACLASS_$_MyClass
.p2align	3, 0x0
_OBJC_METACLASS_$_MyClass:
	.quad	_OBJC_METACLASS_$_MyClass
	.quad	0
	.quad	0
	.quad	0
	.quad	__OBJC_METACLASS_RO_$_MyClass
.section	__DATA,__objc_classlist,regular,no_dead_strip
.p2align	3, 0x0
l_OBJC_LABEL_CLASS_$:
	.quad	_OBJC_CLASS_$_MyClass
.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

