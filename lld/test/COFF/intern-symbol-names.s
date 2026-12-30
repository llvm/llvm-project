# REQUIRES: x86, thread_support

## Before the driver adds the files of a batch to the link in order, it looks up
## their symbol names on the thread pool (the "Intern Symbol Names" row of
## /time). Check that this changes nothing: the same files are read in the same
## order, and the output is the same as with one thread, which skips the step.
##
## The inputs have every kind of symbol whose name an object file looks up (an
## undefined one, a definition, a COMDAT that two files define, a common
## symbol, a weak external, and a definition in an associative COMDAT section,
## which is handled after the others) and an absolute one, whose name is not
## looked up in advance. They also have a regular and a thin archive, whose
## symbol tables are looked up the same way. The object files pull in one
## member of each archive, so the second batch has two members to look at. One
## of those pulls in a third member, which is a batch by itself, and a fourth
## is never loaded.

# RUN: rm -rf %t && split-file %s %t && mkdir %t/t1 %t/t8
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/a.s -o %t/a.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/b.s -o %t/b.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/m1.s -o %t/m1.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/m2.s -o %t/m2.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/m3.s -o %t/m3.obj
# RUN: llvm-mc -filetype=obj -triple=x86_64-windows-msvc %t/unused.s -o %t/unused.obj
# RUN: llvm-ar rcs %t/regular.lib %t/m1.obj %t/unused.obj
# RUN: llvm-ar rcsT %t/thin.lib %t/m2.obj %t/m3.obj

# RUN: lld-link /dll /noentry /brepro /verbose /time /threads:1 \
# RUN:   /out:%t/t1/out.dll /implib:%t/t1/out.lib %t/a.obj %t/b.obj \
# RUN:   %t/regular.lib %t/thin.lib 2>&1 \
# RUN:   | FileCheck %s --check-prefixes=CHECK,T1 --implicit-check-not=": Reading"
# RUN: lld-link /dll /noentry /brepro /verbose /time /threads:8 \
# RUN:   /out:%t/t8/out.dll /implib:%t/t8/out.lib %t/a.obj %t/b.obj \
# RUN:   %t/regular.lib %t/thin.lib 2>&1 \
# RUN:   | FileCheck %s --check-prefixes=CHECK,T8 --implicit-check-not=": Reading"
# RUN: cmp %t/t1/out.dll %t/t8/out.dll
# RUN: cmp %t/t1/out.lib %t/t8/out.lib
# RUN: llvm-readobj --coff-exports %t/t8/out.dll | FileCheck %s --check-prefix=EXPORTS

# CHECK:      : Reading {{.*[/\\]}}a.obj{{$}}
# CHECK:      : Reading {{.*[/\\]}}b.obj{{$}}
# CHECK:      : Reading {{.*[/\\]}}regular.lib{{$}}
# CHECK:      : Reading {{.*[/\\]}}thin.lib{{$}}
# CHECK:      : Reading regular.lib(m1.obj){{$}}
# CHECK:      : Reading {{.*[/\\]}}m2.obj{{$}}
# CHECK:      : Reading {{.*[/\\]}}m3.obj{{$}}
# T1-NOT:     Intern Symbol Names:
# T8:         Intern Symbol Names:

# EXPORTS: Name: a_fn
# EXPORTS: Name: assoc_data
# EXPORTS: Name: common_sym
# EXPORTS: Name: from_later
# EXPORTS: Name: from_regular
# EXPORTS: Name: from_thin
# EXPORTS: Name: inline_fn
# EXPORTS: Name: weak_fn

## A file that cannot be parsed is left to the code that adds it, so the error
## is the same, and comes after the files before it have been read. The error
## is fatal; a link that fails fatally is not run a second time in the same
## process, and only the last run prints.
# RUN: %python -c "open(r'%t/bad.obj', 'wb').write(bytes([0x64, 0x86, 1, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f, 1, 0, 0, 0, 0, 0, 0, 0]))"
# RUN: env LLD_IN_TEST=1 not lld-link /dll /noentry /verbose /threads:8 \
# RUN:   /out:%t/t8/bad.dll %t/a.obj %t/bad.obj %t/b.obj 2>&1 \
# RUN:   | FileCheck %s --check-prefix=BAD
# RUN: env LLD_IN_TEST=1 not lld-link /dll /noentry /verbose /threads:1 \
# RUN:   /out:%t/t1/bad.dll %t/a.obj %t/bad.obj %t/b.obj 2>&1 \
# RUN:   | FileCheck %s --check-prefix=BAD

# BAD:     Reading {{.*[/\\]}}a.obj{{$}}
# BAD:     error: Could not parse {{.*}}bad.obj
# BAD-NOT: Reading {{.*}}b.obj

## The same for a file whose symbol table can be read only in part: a header
## for two symbols, an undefined symbol with a short name, an undefined symbol
## whose name is said to be at offset 0x7fffffff of the string table, and an
## empty string table. The names up to the bad one have been looked up; the
## error is still reported by the code that adds the file.
# RUN: %python -c "open(r'%t/halfbad.obj', 'wb').write(bytes([0x64, 0x86, 0, 0, 0, 0, 0, 0, 20, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0] + list(b'ok_sym') + [0] * 10 + [2, 0] + [0, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f] + [0] * 8 + [2, 0] + [4, 0, 0, 0]))"
# RUN: env LLD_IN_TEST=1 not lld-link /dll /noentry /verbose /threads:8 \
# RUN:   /out:%t/t8/halfbad.dll %t/a.obj %t/halfbad.obj %t/b.obj 2>&1 \
# RUN:   | FileCheck %s --check-prefix=HALFBAD
# RUN: env LLD_IN_TEST=1 not lld-link /dll /noentry /verbose /threads:1 \
# RUN:   /out:%t/t1/halfbad.dll %t/a.obj %t/halfbad.obj %t/b.obj 2>&1 \
# RUN:   | FileCheck %s --check-prefix=HALFBAD

# HALFBAD:     Reading {{.*[/\\]}}a.obj{{$}}
# HALFBAD:     Reading {{.*[/\\]}}halfbad.obj{{$}}
# HALFBAD:     error: string table empty
# HALFBAD-NOT: Reading {{.*}}b.obj

## The same for a file that claims to have 0x7fffffff symbols, far more than it
## has room for. The code that adds the file fails at the name of the section,
## which is said to be in the string table, before it looks at a symbol.
# RUN: %python -c "open(r'%t/badcount.obj', 'wb').write(bytes([0x64, 0x86, 1, 0, 0, 0, 0, 0, 60, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0] + list(b'/4') + [0] * 38 + [0] * 18 + [4, 0, 0, 0]))"
# RUN: env LLD_IN_TEST=1 not lld-link /dll /noentry /verbose /threads:8 \
# RUN:   /out:%t/t8/badcount.dll %t/a.obj %t/badcount.obj %t/b.obj 2>&1 \
# RUN:   | FileCheck %s --check-prefix=BADCOUNT
# RUN: env LLD_IN_TEST=1 not lld-link /dll /noentry /verbose /threads:1 \
# RUN:   /out:%t/t1/badcount.dll %t/a.obj %t/badcount.obj %t/b.obj 2>&1 \
# RUN:   | FileCheck %s --check-prefix=BADCOUNT

# BADCOUNT:     Reading {{.*[/\\]}}a.obj{{$}}
# BADCOUNT:     Reading {{.*[/\\]}}badcount.obj{{$}}
# BADCOUNT:     error: getSectionName failed: #1: string table empty
# BADCOUNT-NOT: Reading {{.*}}b.obj

## The machine type of a link is inferred from the first file that has one. An
## ARM64X file makes this an ARM64X link, and the native files after it use a
## second symbol table. The names that were looked up for the batch in advance
## are then not used: xfunc, which the first file defines in the EC symbol
## table, stays undefined in the native one, unless an archive has a native
## definition.
# RUN: yaml2obj -DMACHINE=ARM64X %t/xfunc.yaml -o %t/arm64x.obj
# RUN: yaml2obj -DMACHINE=ARM64 %t/xfunc.yaml -o %t/xfunc.obj
# RUN: yaml2obj %t/arm64.yaml -o %t/arm64.obj
# RUN: llvm-ar rcs %t/xfunc.lib %t/xfunc.obj
# RUN: not lld-link /dll /noentry /threads:8 /out:%t/t8/arm64x.dll \
# RUN:   %t/arm64x.obj %t/arm64.obj 2>&1 | FileCheck %s --check-prefix=ARM64X
# RUN: not lld-link /dll /noentry /threads:1 /out:%t/t1/arm64x.dll \
# RUN:   %t/arm64x.obj %t/arm64.obj 2>&1 | FileCheck %s --check-prefix=ARM64X
# RUN: lld-link /dll /noentry /brepro /threads:8 /out:%t/t8/arm64x.dll \
# RUN:   %t/arm64x.obj %t/arm64.obj %t/xfunc.lib
# RUN: lld-link /dll /noentry /brepro /threads:1 /out:%t/t1/arm64x.dll \
# RUN:   %t/arm64x.obj %t/arm64.obj %t/xfunc.lib
# RUN: cmp %t/t1/arm64x.dll %t/t8/arm64x.dll

# ARM64X: error: undefined symbol: xfunc (native symbol)

#--- a.s
	.text
	.globl	a_fn
a_fn:
	callq	from_regular
	callq	from_thin
	callq	inline_fn
	callq	weak_fn
	movl	common_sym(%rip), %eax
	movl	$abs_sym, %ecx
	retq

	.section	.text,"xr",discard,inline_fn
	.globl	inline_fn
inline_fn:
	retq

	.section	.rdata,"dr",associative,inline_fn
	.globl	assoc_data
assoc_data:
	.long	42

	.text
	.globl	default_fn
default_fn:
	retq
	.weak	weak_fn
weak_fn = default_fn

	.comm	common_sym, 4, 2

	.section	.drectve,"yni"
	.ascii	" /export:a_fn /export:inline_fn /export:weak_fn /export:common_sym,data"
	.ascii	" /export:from_regular /export:from_thin /export:from_later"
	.ascii	" /export:assoc_data,data"

#--- b.s
	.text
	.globl	b_fn
b_fn:
	callq	a_fn
	callq	inline_fn
	retq

	.section	.text,"xr",discard,inline_fn
	.globl	inline_fn
inline_fn:
	retq

	.globl	abs_sym
abs_sym = 0x1234

	.comm	common_sym, 8, 3

#--- m1.s
	.text
	.globl	from_regular
from_regular:
	callq	from_later
	retq

#--- m2.s
	.text
	.globl	from_thin
from_thin:
	callq	b_fn
	retq

#--- m3.s
	.text
	.globl	from_later
from_later:
	callq	b_fn
	retq

#--- unused.s
	.text
	.globl	never_referenced
never_referenced:
	callq	not_defined_anywhere
	retq

#--- xfunc.yaml
--- !COFF
header:
  Machine:         IMAGE_FILE_MACHINE_[[MACHINE]]
  Characteristics: [  ]
sections:
  - Name:            .text
    Characteristics: [ IMAGE_SCN_CNT_CODE, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ ]
    Alignment:       4
    SectionData:     C0035FD6
symbols:
  - Name:            xfunc
    Value:           0
    SectionNumber:   1
    SimpleType:      IMAGE_SYM_TYPE_NULL
    ComplexType:     IMAGE_SYM_DTYPE_FUNCTION
    StorageClass:    IMAGE_SYM_CLASS_EXTERNAL
...

#--- arm64.yaml
--- !COFF
header:
  Machine:         IMAGE_FILE_MACHINE_ARM64
  Characteristics: [  ]
sections:
  - Name:            .text
    Characteristics: [ IMAGE_SCN_CNT_CODE, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ ]
    Alignment:       4
    SectionData:     C0035FD6
symbols:
  - Name:            yfunc
    Value:           0
    SectionNumber:   1
    SimpleType:      IMAGE_SYM_TYPE_NULL
    ComplexType:     IMAGE_SYM_DTYPE_FUNCTION
    StorageClass:    IMAGE_SYM_CLASS_EXTERNAL
  - Name:            xfunc
    Value:           0
    SectionNumber:   0
    SimpleType:      IMAGE_SYM_TYPE_NULL
    ComplexType:     IMAGE_SYM_DTYPE_FUNCTION
    StorageClass:    IMAGE_SYM_CLASS_EXTERNAL
...
