# REQUIRES: aarch64

# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos -o %t/base.o %t/base.s
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos -o %t/cats1.o %t/cats1.s
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos -o %t/cats2.o %t/cats2.s
# RUN: %lld -arch arm64 -dylib -o %t/base.dylib %t/base.o -lobjc

# RUN: %lld -arch arm64 -dylib -o %t/nomerge.dylib %t/base.dylib %t/cats1.o %t/cats2.o
# RUN: llvm-objdump --objc-meta-data --macho %t/nomerge.dylib | FileCheck %s --check-prefix=NOMERGE

# RUN: %lld -arch arm64 -dylib -o %t/ext.dylib -objc_category_merging %t/base.dylib %t/cats1.o %t/cats2.o
# RUN: llvm-objdump --objc-meta-data --macho %t/ext.dylib | FileCheck %s --check-prefix=EXT

# RUN: %lld -arch arm64 -dylib -o %t/cls.dylib -objc_category_merging %t/base.o %t/cats1.o %t/cats2.o -lobjc
# RUN: llvm-objdump --objc-meta-data --macho %t/cls.dylib | FileCheck %s --check-prefix=CLS

# NOMERGE: Contents of (__DATA_CONST,__objc_catlist) section
# NOMERGE: __OBJC_$_CATEGORY_Foo_$_A
# NOMERGE: __OBJC_$_CATEGORY_Foo_$_B
# NOMERGE: __OBJC_$_CATEGORY_Foo_$_C

# EXT: Contents of (__DATA_CONST,__objc_catlist) section
# EXT: __OBJC_$_CATEGORY_Foo(A|B|C)
# EXT-NEXT:   name {{.*}} A{{$}}
# EXT: instanceMethods
# EXT:   count 3
# EXT:   -[Foo(C) valueC]
# EXT:   -[Foo(B) valueB]
# EXT:   -[Foo(A) valueA]
# EXT: classMethods
# EXT:   count 3
# EXT:   +[Foo(C) cvalueC]
# EXT:   +[Foo(B) cvalueB]
# EXT:   +[Foo(A) cvalueA]
# EXT: protocols
# EXT:   count 3
# EXT:   PC
# EXT:   PB
# EXT:   PA
# EXT: instanceProperties
# EXT:   count 3
# EXT:   name {{.*}} propC
# EXT:   name {{.*}} propB
# EXT:   name {{.*}} propA
# EXT-NOT:  __OBJC_$_CATEGORY_

# CLS: _OBJC_CLASS_$_Foo
# CLS: baseMethods
# CLS:   count 4
# CLS:   -[Foo(C) valueC]
# CLS:   -[Foo(B) valueB]
# CLS:   -[Foo(A) valueA]
# CLS:   -[Foo value]
# CLS: baseProtocols
# CLS:   count 3
# CLS:   PC
# CLS:   PB
# CLS:   PA
# CLS: baseProperties
# CLS:   count 3
# CLS:   propC
# CLS:   propB
# CLS:   propA
# CLS: Meta Class
# CLS: baseMethods
# CLS:   count 4
# CLS:   +[Foo(C) cvalueC]
# CLS:   +[Foo(B) cvalueB]
# CLS:   +[Foo(A) cvalueA]
# CLS:   +[Foo cvalue]
# CLS: baseProperties
# CLS:   count 3
# CLS:   name {{.*}} cpropC
# CLS:   name {{.*}} cpropB
# CLS:   name {{.*}} cpropA
# CLS-NOT:  __objc_catlist

#--- base.m
__attribute__((objc_root_class))
@interface Foo
- (int)value;
+ (int)cvalue;
@end

@implementation Foo
- (int)value { return 1; }
+ (int)cvalue { return 1; }
@end

#--- cats1.m
__attribute__((objc_root_class))
@interface Foo
@end

@protocol PA
@end

@protocol PB
@end

@interface Foo (A) <PA>
@property(readonly) int propA;
@property(class, readonly) int cpropA;
- (int)valueA;
+ (int)cvalueA;
@end

@implementation Foo (A)
@dynamic propA;
@dynamic cpropA;
- (int)valueA { return 2; }
+ (int)cvalueA { return 2; }
@end

@interface Foo (B) <PB>
@property(readonly) long propB;
@property(class, readonly) long cpropB;
- (int)valueB;
+ (int)cvalueB;
@end

@implementation Foo (B)
@dynamic propB;
@dynamic cpropB;
- (int)valueB { return 3; }
+ (int)cvalueB { return 3; }
@end

#--- cats2.m
__attribute__((objc_root_class))
@interface Foo
@end

@protocol PC
@end

@interface Foo (C) <PC>
@property(readonly) char propC;
@property(class, readonly) char cpropC;
- (int)valueC;
+ (int)cvalueC;
@end

@implementation Foo (C)
@dynamic propC;
@dynamic cpropC;
- (int)valueC { return 4; }
+ (int)cvalueC { return 4; }
@end

#--- gen
clang -target arm64-apple-macos11.0 -O3 -S -o - base.m
echo '#--- cats1.s'
clang -target arm64-apple-macos11.0 -O3 -S -o - cats1.m
echo '#--- cats2.s'
clang -target arm64-apple-macos11.0 -O3 -S -o - cats2.m
#--- base.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.p2align	2                               ; -- Begin function -[Foo value]
"-[Foo value]":                         ; @"\01-[Foo value]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #1                          ; =0x1
	ret
	.cfi_endproc
                                        ; -- End function
	.p2align	2                               ; -- Begin function +[Foo cvalue]
"+[Foo cvalue]":                        ; @"\01+[Foo cvalue]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #1                          ; =0x1
	ret
	.cfi_endproc
                                        ; -- End function
	.section	__DATA,__objc_data
	.globl	_OBJC_CLASS_$_Foo               ; @"OBJC_CLASS_$_Foo"
	.p2align	3, 0x0
_OBJC_CLASS_$_Foo:
	.quad	_OBJC_METACLASS_$_Foo
	.quad	0
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_CLASS_RO_$_Foo

	.globl	_OBJC_METACLASS_$_Foo           ; @"OBJC_METACLASS_$_Foo"
	.p2align	3, 0x0
_OBJC_METACLASS_$_Foo:
	.quad	_OBJC_METACLASS_$_Foo
	.quad	_OBJC_CLASS_$_Foo
	.quad	__objc_empty_cache
	.quad	0
	.quad	__OBJC_METACLASS_RO_$_Foo

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_:                     ; @OBJC_CLASS_NAME_
	.asciz	"Foo"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_:                  ; @OBJC_METH_VAR_NAME_
	.asciz	"cvalue"

	.section	__TEXT,__objc_methtype,cstring_literals
l_OBJC_METH_VAR_TYPE_:                  ; @OBJC_METH_VAR_TYPE_
	.asciz	"i16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CLASS_METHODS_Foo"
__OBJC_$_CLASS_METHODS_Foo:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"+[Foo cvalue]"

	.p2align	3, 0x0                          ; @"_OBJC_METACLASS_RO_$_Foo"
__OBJC_METACLASS_RO_$_Foo:
	.long	3                               ; 0x3
	.long	40                              ; 0x28
	.long	40                              ; 0x28
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_
	.quad	__OBJC_$_CLASS_METHODS_Foo
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.1:                ; @OBJC_METH_VAR_NAME_.1
	.asciz	"value"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_INSTANCE_METHODS_Foo"
__OBJC_$_INSTANCE_METHODS_Foo:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_.1
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Foo value]"

	.p2align	3, 0x0                          ; @"_OBJC_CLASS_RO_$_Foo"
__OBJC_CLASS_RO_$_Foo:
	.long	2                               ; 0x2
	.long	0                               ; 0x0
	.long	0                               ; 0x0
	.space	4
	.quad	0
	.quad	l_OBJC_CLASS_NAME_
	.quad	__OBJC_$_INSTANCE_METHODS_Foo
	.quad	0
	.quad	0
	.quad	0
	.quad	0

	.section	__DATA,__objc_classlist,regular,no_dead_strip
	.p2align	3, 0x0                          ; @"OBJC_LABEL_CLASS_$"
l_OBJC_LABEL_CLASS_$:
	.quad	_OBJC_CLASS_$_Foo

	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
#--- cats1.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.p2align	2                               ; -- Begin function -[Foo(A) valueA]
"-[Foo(A) valueA]":                     ; @"\01-[Foo(A) valueA]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #2                          ; =0x2
	ret
	.cfi_endproc
                                        ; -- End function
	.p2align	2                               ; -- Begin function +[Foo(A) cvalueA]
"+[Foo(A) cvalueA]":                    ; @"\01+[Foo(A) cvalueA]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #2                          ; =0x2
	ret
	.cfi_endproc
                                        ; -- End function
	.p2align	2                               ; -- Begin function -[Foo(B) valueB]
"-[Foo(B) valueB]":                     ; @"\01-[Foo(B) valueB]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #3                          ; =0x3
	ret
	.cfi_endproc
                                        ; -- End function
	.p2align	2                               ; -- Begin function +[Foo(B) cvalueB]
"+[Foo(B) cvalueB]":                    ; @"\01+[Foo(B) cvalueB]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #3                          ; =0x3
	ret
	.cfi_endproc
                                        ; -- End function
	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_:                     ; @OBJC_CLASS_NAME_
	.asciz	"A"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_:                  ; @OBJC_METH_VAR_NAME_
	.asciz	"valueA"

	.section	__TEXT,__objc_methtype,cstring_literals
l_OBJC_METH_VAR_TYPE_:                  ; @OBJC_METH_VAR_TYPE_
	.asciz	"i16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A"
__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Foo(A) valueA]"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.1:                ; @OBJC_METH_VAR_NAME_.1
	.asciz	"cvalueA"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_A"
__OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_A:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_.1
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"+[Foo(A) cvalueA]"

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.2:                   ; @OBJC_CLASS_NAME_.2
	.asciz	"PA"

	.private_extern	__OBJC_PROTOCOL_$_PA    ; @"_OBJC_PROTOCOL_$_PA"
	.section	__DATA,__data
	.globl	__OBJC_PROTOCOL_$_PA
	.weak_definition	__OBJC_PROTOCOL_$_PA
	.p2align	3, 0x0
__OBJC_PROTOCOL_$_PA:
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.2
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	96                              ; 0x60
	.long	0                               ; 0x0
	.quad	0
	.quad	0
	.quad	0

	.private_extern	__OBJC_LABEL_PROTOCOL_$_PA ; @"_OBJC_LABEL_PROTOCOL_$_PA"
	.section	__DATA,__objc_protolist,coalesced,no_dead_strip
	.globl	__OBJC_LABEL_PROTOCOL_$_PA
	.weak_definition	__OBJC_LABEL_PROTOCOL_$_PA
	.p2align	3, 0x0
__OBJC_LABEL_PROTOCOL_$_PA:
	.quad	__OBJC_PROTOCOL_$_PA

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_CATEGORY_PROTOCOLS_$_Foo_$_A"
__OBJC_CATEGORY_PROTOCOLS_$_Foo_$_A:
	.quad	1                               ; 0x1
	.quad	__OBJC_PROTOCOL_$_PA
	.quad	0

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_PROP_NAME_ATTR_:                 ; @OBJC_PROP_NAME_ATTR_
	.asciz	"propA"

l_OBJC_PROP_NAME_ATTR_.3:               ; @OBJC_PROP_NAME_ATTR_.3
	.asciz	"Ti,R,D"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_PROP_LIST_Foo_$_A"
__OBJC_$_PROP_LIST_Foo_$_A:
	.long	16                              ; 0x10
	.long	1                               ; 0x1
	.quad	l_OBJC_PROP_NAME_ATTR_
	.quad	l_OBJC_PROP_NAME_ATTR_.3

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_PROP_NAME_ATTR_.4:               ; @OBJC_PROP_NAME_ATTR_.4
	.asciz	"cpropA"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CLASS_PROP_LIST_Foo_$_A"
__OBJC_$_CLASS_PROP_LIST_Foo_$_A:
	.long	16                              ; 0x10
	.long	1                               ; 0x1
	.quad	l_OBJC_PROP_NAME_ATTR_.4
	.quad	l_OBJC_PROP_NAME_ATTR_.3

	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_Foo_$_A"
__OBJC_$_CATEGORY_Foo_$_A:
	.quad	l_OBJC_CLASS_NAME_
	.quad	_OBJC_CLASS_$_Foo
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_A
	.quad	__OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_A
	.quad	__OBJC_CATEGORY_PROTOCOLS_$_Foo_$_A
	.quad	__OBJC_$_PROP_LIST_Foo_$_A
	.quad	__OBJC_$_CLASS_PROP_LIST_Foo_$_A
	.long	64                              ; 0x40
	.space	4

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.5:                   ; @OBJC_CLASS_NAME_.5
	.asciz	"B"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.6:                ; @OBJC_METH_VAR_NAME_.6
	.asciz	"valueB"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_B"
__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_B:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_.6
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Foo(B) valueB]"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.7:                ; @OBJC_METH_VAR_NAME_.7
	.asciz	"cvalueB"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_B"
__OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_B:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_.7
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"+[Foo(B) cvalueB]"

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.8:                   ; @OBJC_CLASS_NAME_.8
	.asciz	"PB"

	.private_extern	__OBJC_PROTOCOL_$_PB    ; @"_OBJC_PROTOCOL_$_PB"
	.section	__DATA,__data
	.globl	__OBJC_PROTOCOL_$_PB
	.weak_definition	__OBJC_PROTOCOL_$_PB
	.p2align	3, 0x0
__OBJC_PROTOCOL_$_PB:
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.8
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	96                              ; 0x60
	.long	0                               ; 0x0
	.quad	0
	.quad	0
	.quad	0

	.private_extern	__OBJC_LABEL_PROTOCOL_$_PB ; @"_OBJC_LABEL_PROTOCOL_$_PB"
	.section	__DATA,__objc_protolist,coalesced,no_dead_strip
	.globl	__OBJC_LABEL_PROTOCOL_$_PB
	.weak_definition	__OBJC_LABEL_PROTOCOL_$_PB
	.p2align	3, 0x0
__OBJC_LABEL_PROTOCOL_$_PB:
	.quad	__OBJC_PROTOCOL_$_PB

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_CATEGORY_PROTOCOLS_$_Foo_$_B"
__OBJC_CATEGORY_PROTOCOLS_$_Foo_$_B:
	.quad	1                               ; 0x1
	.quad	__OBJC_PROTOCOL_$_PB
	.quad	0

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_PROP_NAME_ATTR_.9:               ; @OBJC_PROP_NAME_ATTR_.9
	.asciz	"propB"

l_OBJC_PROP_NAME_ATTR_.10:              ; @OBJC_PROP_NAME_ATTR_.10
	.asciz	"Tq,R,D"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_PROP_LIST_Foo_$_B"
__OBJC_$_PROP_LIST_Foo_$_B:
	.long	16                              ; 0x10
	.long	1                               ; 0x1
	.quad	l_OBJC_PROP_NAME_ATTR_.9
	.quad	l_OBJC_PROP_NAME_ATTR_.10

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_PROP_NAME_ATTR_.11:              ; @OBJC_PROP_NAME_ATTR_.11
	.asciz	"cpropB"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CLASS_PROP_LIST_Foo_$_B"
__OBJC_$_CLASS_PROP_LIST_Foo_$_B:
	.long	16                              ; 0x10
	.long	1                               ; 0x1
	.quad	l_OBJC_PROP_NAME_ATTR_.11
	.quad	l_OBJC_PROP_NAME_ATTR_.10

	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_Foo_$_B"
__OBJC_$_CATEGORY_Foo_$_B:
	.quad	l_OBJC_CLASS_NAME_.5
	.quad	_OBJC_CLASS_$_Foo
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_B
	.quad	__OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_B
	.quad	__OBJC_CATEGORY_PROTOCOLS_$_Foo_$_B
	.quad	__OBJC_$_PROP_LIST_Foo_$_B
	.quad	__OBJC_$_CLASS_PROP_LIST_Foo_$_B
	.long	64                              ; 0x40
	.space	4

	.section	__DATA,__objc_catlist,regular,no_dead_strip
	.p2align	3, 0x0                          ; @"OBJC_LABEL_CATEGORY_$"
l_OBJC_LABEL_CATEGORY_$:
	.quad	__OBJC_$_CATEGORY_Foo_$_A
	.quad	__OBJC_$_CATEGORY_Foo_$_B

	.no_dead_strip	__OBJC_LABEL_PROTOCOL_$_PA
	.no_dead_strip	__OBJC_LABEL_PROTOCOL_$_PB
	.no_dead_strip	__OBJC_PROTOCOL_$_PA
	.no_dead_strip	__OBJC_PROTOCOL_$_PB
	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
#--- cats2.s
	.build_version macos, 11, 0
	.section	__TEXT,__text,regular,pure_instructions
	.p2align	2                               ; -- Begin function -[Foo(C) valueC]
"-[Foo(C) valueC]":                     ; @"\01-[Foo(C) valueC]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #4                          ; =0x4
	ret
	.cfi_endproc
                                        ; -- End function
	.p2align	2                               ; -- Begin function +[Foo(C) cvalueC]
"+[Foo(C) cvalueC]":                    ; @"\01+[Foo(C) cvalueC]"
	.cfi_startproc
; %bb.0:                                ; %entry
	mov	w0, #4                          ; =0x4
	ret
	.cfi_endproc
                                        ; -- End function
	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_:                     ; @OBJC_CLASS_NAME_
	.asciz	"C"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_:                  ; @OBJC_METH_VAR_NAME_
	.asciz	"valueC"

	.section	__TEXT,__objc_methtype,cstring_literals
l_OBJC_METH_VAR_TYPE_:                  ; @OBJC_METH_VAR_TYPE_
	.asciz	"i16@0:8"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_C"
__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_C:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"-[Foo(C) valueC]"

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_METH_VAR_NAME_.1:                ; @OBJC_METH_VAR_NAME_.1
	.asciz	"cvalueC"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_C"
__OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_C:
	.long	24                              ; 0x18
	.long	1                               ; 0x1
	.quad	l_OBJC_METH_VAR_NAME_.1
	.quad	l_OBJC_METH_VAR_TYPE_
	.quad	"+[Foo(C) cvalueC]"

	.section	__TEXT,__objc_classname,cstring_literals
l_OBJC_CLASS_NAME_.2:                   ; @OBJC_CLASS_NAME_.2
	.asciz	"PC"

	.private_extern	__OBJC_PROTOCOL_$_PC    ; @"_OBJC_PROTOCOL_$_PC"
	.section	__DATA,__data
	.globl	__OBJC_PROTOCOL_$_PC
	.weak_definition	__OBJC_PROTOCOL_$_PC
	.p2align	3, 0x0
__OBJC_PROTOCOL_$_PC:
	.quad	0
	.quad	l_OBJC_CLASS_NAME_.2
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.long	96                              ; 0x60
	.long	0                               ; 0x0
	.quad	0
	.quad	0
	.quad	0

	.private_extern	__OBJC_LABEL_PROTOCOL_$_PC ; @"_OBJC_LABEL_PROTOCOL_$_PC"
	.section	__DATA,__objc_protolist,coalesced,no_dead_strip
	.globl	__OBJC_LABEL_PROTOCOL_$_PC
	.weak_definition	__OBJC_LABEL_PROTOCOL_$_PC
	.p2align	3, 0x0
__OBJC_LABEL_PROTOCOL_$_PC:
	.quad	__OBJC_PROTOCOL_$_PC

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_CATEGORY_PROTOCOLS_$_Foo_$_C"
__OBJC_CATEGORY_PROTOCOLS_$_Foo_$_C:
	.quad	1                               ; 0x1
	.quad	__OBJC_PROTOCOL_$_PC
	.quad	0

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_PROP_NAME_ATTR_:                 ; @OBJC_PROP_NAME_ATTR_
	.asciz	"propC"

l_OBJC_PROP_NAME_ATTR_.3:               ; @OBJC_PROP_NAME_ATTR_.3
	.asciz	"Tc,R,D"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_PROP_LIST_Foo_$_C"
__OBJC_$_PROP_LIST_Foo_$_C:
	.long	16                              ; 0x10
	.long	1                               ; 0x1
	.quad	l_OBJC_PROP_NAME_ATTR_
	.quad	l_OBJC_PROP_NAME_ATTR_.3

	.section	__TEXT,__objc_methname,cstring_literals
l_OBJC_PROP_NAME_ATTR_.4:               ; @OBJC_PROP_NAME_ATTR_.4
	.asciz	"cpropC"

	.section	__DATA,__objc_const
	.p2align	3, 0x0                          ; @"_OBJC_$_CLASS_PROP_LIST_Foo_$_C"
__OBJC_$_CLASS_PROP_LIST_Foo_$_C:
	.long	16                              ; 0x10
	.long	1                               ; 0x1
	.quad	l_OBJC_PROP_NAME_ATTR_.4
	.quad	l_OBJC_PROP_NAME_ATTR_.3

	.p2align	3, 0x0                          ; @"_OBJC_$_CATEGORY_Foo_$_C"
__OBJC_$_CATEGORY_Foo_$_C:
	.quad	l_OBJC_CLASS_NAME_
	.quad	_OBJC_CLASS_$_Foo
	.quad	__OBJC_$_CATEGORY_INSTANCE_METHODS_Foo_$_C
	.quad	__OBJC_$_CATEGORY_CLASS_METHODS_Foo_$_C
	.quad	__OBJC_CATEGORY_PROTOCOLS_$_Foo_$_C
	.quad	__OBJC_$_PROP_LIST_Foo_$_C
	.quad	__OBJC_$_CLASS_PROP_LIST_Foo_$_C
	.long	64                              ; 0x40
	.space	4

	.section	__DATA,__objc_catlist,regular,no_dead_strip
	.p2align	3, 0x0                          ; @"OBJC_LABEL_CATEGORY_$"
l_OBJC_LABEL_CATEGORY_$:
	.quad	__OBJC_$_CATEGORY_Foo_$_C

	.no_dead_strip	__OBJC_LABEL_PROTOCOL_$_PC
	.no_dead_strip	__OBJC_PROTOCOL_$_PC
	.section	__DATA,__objc_imageinfo,regular,no_dead_strip
L_OBJC_IMAGE_INFO:
	.long	0
	.long	64

.subsections_via_symbols
