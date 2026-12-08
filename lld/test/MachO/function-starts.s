# REQUIRES: x86

# RUN: rm -rf %t; split-file %s %t

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/basic.s -o %t/basic.o
# RUN: %lld -lSystem %t/basic.o -o %t/basic
# RUN: llvm-objdump --syms %t/basic > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/basic >> %t/objdump
# RUN: FileCheck %s --check-prefix=BASIC < %t/objdump

# BASIC-LABEL: SYMBOL TABLE:
# BASIC-NEXT:  [[#%x,MAIN:]] g F __TEXT,__text _main
# BASIC-NEXT:  [[#%x,F1:]] g F __TEXT,__text _f1
# BASIC-NEXT:  [[#%x,F2:]] g F __TEXT,__text _f2
# BASIC-LABEL: basic:
# BASIC:       [[#F1]]
# BASIC:       [[#F2]]
# BASIC:       [[#MAIN]]

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/alias.s -o %t/alias.o
# RUN: %lld -lSystem %t/alias.o -o %t/alias
# RUN: llvm-objdump --syms  %t/alias > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/alias >> %t/objdump
# RUN: FileCheck %s --check-prefix=ALIAS < %t/objdump

# ALIAS-LABEL: SYMBOL TABLE:
# ALIAS-NEXT:  [[#%x,F2:]] l F __TEXT,__text _f2
# ALIAS-NEXT:  [[#%x,MAIN:]] g F __TEXT,__text _main
# ALIAS-NEXT:  [[#%x,F1:]] g F __TEXT,__text _f1
# ALIAS-LABEL: alias:
# ALIAS:       [[#F1]]
# ALIAS:       [[#MAIN]]

# RUN: %lld %t/basic.o -no_function_starts -o %t/basic-no-function-starts
# RUN: llvm-objdump --macho --function-starts %t/basic-no-function-starts | FileCheck %s --check-prefix=NO-FUNCTION-STARTS
# NO-FUNCTION-STARTS: basic-no-function-starts:
# NO-FUNCTION-STARTS-EMPTY:

# RUN: %lld -lSystem %t/basic.o -no_function_starts -function_starts -o %t/basic-explicit
# RUN: llvm-objdump --syms %t/basic > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/basic >> %t/objdump
# RUN: FileCheck %s --check-prefix=BASIC < %t/objdump

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/local.s -o %t/local.o
# RUN: %lld -lSystem %t/local.o -o %t/local
# RUN: llvm-objdump --syms %t/local > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/local >> %t/objdump
# RUN: FileCheck %s --check-prefix=LOCAL < %t/objdump

# LOCAL-LABEL: SYMBOL TABLE:
# LOCAL-NEXT:  [[#%x,F1:]] l F __TEXT,__text +[Foo bar]
# LOCAL-NEXT:  [[#%x,F2:]] l F __TEXT,__text _foo
# LOCAL:       [[#%x,F3:]] g F __TEXT,__text _main
# LOCAL-LABEL: local:
# LOCAL:       [[#F1]]
# LOCAL:       [[#F2]]
# LOCAL:       [[#F3]]

## Identical functions folded by ICF emit a single deduplicated entry, and
## multi-symbol sections (.alt_entry) emit every function start in order.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/icf.s -o %t/icf.o
# RUN: %lld -lSystem --icf=all %t/icf.o -o %t/icf
# RUN: llvm-objdump --syms %t/icf > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/icf >> %t/objdump
# RUN: FileCheck %s --check-prefix=ICF < %t/objdump

# ICF-LABEL: SYMBOL TABLE:
# ICF-DAG:   [[#%x,F1:]] g F __TEXT,__text _f1
# ICF-DAG:   [[#%x,ALT_START:]] g F __TEXT,__text _alt_start
# ICF-DAG:   [[#%x,ALT_MID:]] g F __TEXT,__text _alt_mid
# ICF-DAG:   [[#%x,MAIN:]] g F __TEXT,__text _main
# ICF-LABEL: icf:
# ICF-NEXT:  [[#F1]]
# ICF-NEXT:  [[#ALT_START]]
# ICF-NEXT:  [[#ALT_MID]]
# ICF-NEXT:  [[#MAIN]]
# ICF-EMPTY:

## Code and non-code sections merged into one output section via -rename_section
## only emit function starts for the code inputs.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/rename.s -o %t/rename.o
# RUN: %lld -lSystem -rename_section __TEXT __mytext __CUSTOM __mixed \
# RUN:   -rename_section __DATA __mydata __CUSTOM __mixed %t/rename.o -o %t/rename
# RUN: llvm-objdump --syms %t/rename > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/rename >> %t/objdump
# RUN: FileCheck %s --check-prefix=RENAME < %t/objdump

# RENAME-LABEL: SYMBOL TABLE:
# RENAME-DAG:   [[#%x,MAIN:]] g F __TEXT,__text _main
# RENAME-DAG:   [[#%x,MOVED:]] g O __CUSTOM,__mixed _moved{{$}}
# RENAME-DAG:   {{[0-9a-f]+}} g O __CUSTOM,__mixed _moved_data{{$}}
# RENAME-LABEL: rename:
# RENAME-NEXT:  [[#MAIN]]
# RENAME-NEXT:  [[#MOVED]]
# RENAME-EMPTY:

## Dead-stripped subsections must not emit function starts.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/dead-strip.s -o %t/dead-strip.o
# RUN: %lld -lSystem -dead_strip %t/dead-strip.o -o %t/dead-strip
# RUN: llvm-objdump --syms %t/dead-strip > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/dead-strip >> %t/objdump
# RUN: FileCheck %s --check-prefix=DEAD < %t/objdump

# DEAD-LABEL: SYMBOL TABLE:
# DEAD-DAG:   [[#%x,MAIN:]] g F __TEXT,__text _main
# DEAD-NOT:   _dead
# DEAD-LABEL: dead-strip:
# DEAD-NEXT:  [[#MAIN]]
# DEAD-EMPTY:

## A weak code symbol overridden by a strong absolute symbol leaves the symbol
## in the coalesced section's list, but must not emit a function start.
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/weak-abs-a.s -o %t/weak-abs-a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %t/weak-abs-b.s -o %t/weak-abs-b.o
# RUN: %lld -lSystem %t/weak-abs-a.o %t/weak-abs-b.o -o %t/weak-abs
# RUN: llvm-objdump --syms %t/weak-abs > %t/objdump
# RUN: llvm-objdump --macho --function-starts %t/weak-abs >> %t/objdump
# RUN: FileCheck %s --check-prefix=WEAK-ABS < %t/objdump

# WEAK-ABS-LABEL: SYMBOL TABLE:
# WEAK-ABS-DAG:   [[#%x,MAIN:]] g F __TEXT,__text _main
# WEAK-ABS-DAG:   0000000000001234 g *ABS* _weak_fn
# WEAK-ABS-LABEL: weak-abs:
# WEAK-ABS-NEXT:  [[#MAIN]]
# WEAK-ABS-EMPTY:

#--- basic.s
.section  __TEXT,__text,regular,pure_instructions
.globl  _f1
.globl  _f2
.globl  _main
_f1:
  retq
_f2:
  retq
_main:
  retq

#--- alias.s
.section  __TEXT,__text,regular,pure_instructions
.globl  _f1
.equiv  _f2, _f1
.globl  _main
_f1:
  retq
_main:
  retq

#--- local.s
.section __TEXT,__text
"+[Foo bar]":
  retq

_foo:
  retq

.globl _main
_main:
  retq

#--- icf.s
.section __TEXT,__text,regular,pure_instructions
.globl _f1, _f2, _alt_start, _alt_mid, _main
_f1:
  nop
  retq
_f2:
  nop
  retq
_alt_start:
  nop
.alt_entry _alt_mid
_alt_mid:
  retq
_main:
  callq _f1
  callq _f2
  callq _alt_start
  retq
.subsections_via_symbols

#--- rename.s
.section __DATA,__mydata,regular
.globl _moved_data
_moved_data:
  .quad 42

.section __TEXT,__mytext,regular,pure_instructions
.globl _moved
_moved:
  retq

.section __TEXT,__text,regular,pure_instructions
.globl _main
_main:
  callq _moved
  retq

#--- dead-strip.s
.section __TEXT,__text,regular,pure_instructions
.globl _main
_main:
  retq
_dead:
  retq
.subsections_via_symbols

#--- weak-abs-a.s
.section __TEXT,__text,regular,pure_instructions
.globl _weak_fn, _main
.weak_definition _weak_fn
_weak_fn:
  retq
_main:
  retq
.subsections_via_symbols

#--- weak-abs-b.s
.globl _weak_fn
_weak_fn = 0x1234
