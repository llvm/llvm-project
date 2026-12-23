# REQUIRES: aarch64

# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos -o %t/base.o %t/base.s
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos -o %t/first.o %t/first.s
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos -o %t/second.o %t/second.s
# RUN: %lld -arch arm64 -dylib -o %t/base.dylib %t/base.o -lobjc
# RUN: %lld -arch arm64 -dylib -no_objc_category_merging -o %t/unmerged.dylib %t/base.dylib %t/first.o %t/second.o
# RUN: llvm-objdump --macho --section-headers --objc-meta-data %t/unmerged.dylib | FileCheck %s --check-prefixes=CHECK,UNMERGED --implicit-check-not='__OBJC_$_CATEGORY_'
# RUN: %no-fatal-warnings-lld -arch arm64 -dylib -objc_category_merging -o %t/out.dylib %t/base.dylib %t/first.o %t/second.o
# RUN: llvm-objdump --macho --section-headers --objc-meta-data %t/out.dylib | FileCheck %s --check-prefixes=CHECK,MERGED --implicit-check-not='__OBJC_$_CATEGORY_'

# UNMERGED: __objc_catlist 00000020
# MERGED: __objc_catlist 00000018
# CHECK-LABEL: Contents of (__DATA_CONST,__objc_catlist) section
# CHECK: __OBJC_$_CATEGORY_Foo_$_A
# UNMERGED: __OBJC_$_CATEGORY_Bar_$_X
# MERGED: __OBJC_$_CATEGORY_Bar(X|Y)
# CHECK: __OBJC_$_CATEGORY_Baz_$_B
# UNMERGED: __OBJC_$_CATEGORY_Bar_$_Y

#--- classes.h
__attribute__((objc_root_class))
@interface Foo
@end
__attribute__((objc_root_class))
@interface Bar
@end
__attribute__((objc_root_class))
@interface Baz
@end

#--- base.m
#import "classes.h"
@implementation Foo
@end
@implementation Bar
@end
@implementation Baz
@end

#--- first.m
#import "classes.h"
@implementation Foo (A)
- (int)a { return 1; }
@end
@implementation Bar (X)
- (int)x { return 2; }
@end

#--- second.m
#import "classes.h"
@implementation Baz (B)
- (int)b { return 3; }
@end

@implementation Bar (Y)
- (int)y { return 4; }
@end

#--- gen
clang -target arm64-apple-macos11 -O2 -fno-verbose-asm -S base.m -o -
echo '#--- first.s'
clang -target arm64-apple-macos11 -O2 -fno-verbose-asm -S first.m -o -
echo '#--- second.s'
clang -target arm64-apple-macos11 -O2 -fno-verbose-asm -S second.m -o -

#--- base.s
	.build_version macos, 11, 0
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
l_OBJC_CLASS_NAME_:
	.asciz	"Foo"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_METACLASS_RO_$_Foo:
	.long	3
	.long	40
	.long	40
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_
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
	.quad	l_OBJC_CLASS_NAME_
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.section	__DATA,__objc_data
	.globl	_OBJC_CLASS_$_Bar
	.p2align	3, 0x0
_OBJC_CLASS_$_Bar:
	.quad	_OBJC_METACLASS_$_Bar
	.quad	0
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_CLASS_RO_$_Bar

	.globl	_OBJC_METACLASS_$_Bar
	.p2align	3, 0x0
_OBJC_METACLASS_$_Bar:
	.quad	_OBJC_METACLASS_$_Bar
	.quad	_OBJC_CLASS_$_Bar
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_METACLASS_RO_$_Bar

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.1:
	.asciz	"Bar"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_METACLASS_RO_$_Bar:
	.long	3
	.long	40
	.long	40
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.1
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.p2align	3, 0x0
__OBJC_CLASS_RO_$_Bar:
	.long	2
	.long	0
	.long	0
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.1
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.section	__DATA,__objc_data
	.globl	_OBJC_CLASS_$_Baz
	.p2align	3, 0x0
_OBJC_CLASS_$_Baz:
	.quad	_OBJC_METACLASS_$_Baz
	.quad	0
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_CLASS_RO_$_Baz

	.globl	_OBJC_METACLASS_$_Baz
	.p2align	3, 0x0
_OBJC_METACLASS_$_Baz:
	.quad	_OBJC_METACLASS_$_Baz
	.quad	_OBJC_CLASS_$_Baz
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_METACLASS_RO_$_Baz

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.2:
	.asciz	"Baz"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_METACLASS_RO_$_Baz:
	.long	3
	.long	40
	.long	40
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.2
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.p2align	3, 0x0
__OBJC_CLASS_RO_$_Baz:
	.long	2
	.long	0
	.long	0
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.2
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.section	__DATA,__objc_classlist,regular,no_dead_strip
	.p2align	3, 0x0
l_OBJC_LABEL_CLASS_$:
	.quad	_OBJC_CLASS_$_Foo
	.quad	_OBJC_CLASS_$_Bar
	.quad	_OBJC_CLASS_$_Baz

	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
#--- first.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.p2align	2
"-[Foo(A) a]":
	.cfi_startproc
	mov	w0, #1
	ret
	.cfi_endproc

	.p2align	2
"-[Bar(X) x]":
	.cfi_startproc
	mov	w0, #2
	ret
	.cfi_endproc

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_:
	.asciz	"A"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_:
	.asciz	"a"

	.section	__TEXT,__objc_methtype,cstring_literals
l_OBJC_METH_VAR_TYPE_:
	.asciz	"i16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A:
	.long	24
	.long	1
	.quad	l_OBJC_METH_VAR_NAME_
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Foo(A) a]"

	.p2align	3, 0x0
__OBJC_$_CATEGORY_Foo_$_A:
	.quad	l_OBJC_CLASS_NAME_
	.quad	_OBJC_CLASS_$_Foo
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	64
	.space	4

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.1:
	.asciz	"X"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.2:
	.asciz	"x"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_$_CATEGORY_INSTANCE_METHODS_Bar_$_X:
	.long	24
	.long	1
	.quad	l_OBJC_METH_VAR_NAME_.2
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Bar(X) x]"

	.p2align	3, 0x0
__OBJC_$_CATEGORY_Bar_$_X:
	.quad	l_OBJC_CLASS_NAME_.1
	.quad	_OBJC_CLASS_$_Bar
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Bar_$_X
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
	.quad	__OBJC_$_CATEGORY_Bar_$_X

	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
#--- second.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.p2align	2
"-[Baz(B) b]":
	.cfi_startproc
	mov	w0, #3
	ret
	.cfi_endproc

	.p2align	2
"-[Bar(Y) y]":
	.cfi_startproc
	mov	w0, #4
	ret
	.cfi_endproc

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_:
	.asciz	"B"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_:
	.asciz	"b"

	.section	__TEXT,__objc_methtype,cstring_literals
l_OBJC_METH_VAR_TYPE_:
	.asciz	"i16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_$_CATEGORY_INSTANCE_METHODS_Baz_$_B:
	.long	24
	.long	1
	.quad	l_OBJC_METH_VAR_NAME_
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Baz(B) b]"

	.p2align	3, 0x0
__OBJC_$_CATEGORY_Baz_$_B:
	.quad	l_OBJC_CLASS_NAME_
	.quad	_OBJC_CLASS_$_Baz
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Baz_$_B
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	64
	.space	4

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.1:
	.asciz	"Y"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.2:
	.asciz	"y"

	.section	__DATA,__objc_const
	.p2align	3, 0x0
__OBJC_$_CATEGORY_INSTANCE_METHODS_Bar_$_Y:
	.long	24
	.long	1
	.quad	l_OBJC_METH_VAR_NAME_.2
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Bar(Y) y]"

	.p2align	3, 0x0
__OBJC_$_CATEGORY_Bar_$_Y:
	.quad	l_OBJC_CLASS_NAME_.1
	.quad	_OBJC_CLASS_$_Bar
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Bar_$_Y
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	64
	.space	4

	.section	__DATA,__objc_catlist,regular,no_dead_strip
	.p2align	3, 0x0
l_OBJC_LABEL_CATEGORY_$:
	.quad	__OBJC_$_CATEGORY_Baz_$_B
	.quad	__OBJC_$_CATEGORY_Bar_$_Y

	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
