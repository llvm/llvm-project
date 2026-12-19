## Check that ICF does not fold functions with identical code that catch
## different exception types. The dynamic linker fills in the pointers of
## indirect type references, and the file holds zero for each of them. A
## catch-all entry is zero as well. An absolute and a PC-relative reference
## to the same address in the file are different addresses once the shared
## object is loaded.

# REQUIRES: system-linux

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-linux %s -o %t.o
# RUN: ld.lld -shared -q --no-apply-dynamic-relocs \
# RUN:   --section-start=.pinned=0x20000 %t.o -o %t.so
# RUN: llvm-readelf -r %t.so | FileCheck %s --check-prefix=CHECK-REL
# RUN: llvm-bolt %t.so -o %t.bolt --icf=all | FileCheck %s
# RUN: llvm-nm -n %t.bolt | FileCheck %s --check-prefix=CHECK-NM

## The pointer to _ZTI1A is at the address that the absolute entries use.
# CHECK-REL: {{0+}}20000 {{.*}} R_X86_64_64 {{.*}} _ZTI1A

## Only functions with the same encoding and the same pointer or type fold.
# CHECK: BOLT-INFO: ICF folded 2 out of {{[0-9]+}} functions

# CHECK-NM:      [[#%x,CATCH_A:]] T catch_a
# CHECK-NM-NEXT: [[#CATCH_A]] T catch_a_again
# CHECK-NM:      [[#%x,DIRECT:]] T catch_direct
# CHECK-NM-NEXT: [[#DIRECT]] T catch_direct_again

  .macro catcher name, encoding, type
  .globl \name
  .type \name, @function
\name:
  .cfi_startproc
  .cfi_personality 0x9b, .Lpersonality
  .cfi_lsda 0x1b, .Llsda\@
  callq may_throw@PLT
.Lend\@:
  retq
.Lpad\@:
  retq
  .cfi_endproc
  .size \name, .-\name

  .pushsection .gcc_except_table,"a",@progbits
.Llsda\@:
  .byte 0xff                        # LPStart is omitted
  .byte \encoding                   # Type encoding
  .uleb128 .Ltypes\@ - .Lcalls\@
.Lcalls\@:
  .byte 1                           # Call sites are uleb128
  .uleb128 4                        # Call site table length
  .uleb128 0, .Lend\@ - \name, .Lpad\@ - \name, 1
  .sleb128 1, 0                     # Catch type 1, no next action
  .long \type                       # Type 1
.Ltypes\@:
  .popsection
  .endm

  .text
## 0x9b: indirect pcrel sdata4. 0x83: indirect udata4.
  catcher catch_a, 0x9b, .Lptr_a - .
  catcher catch_a_again, 0x9b, .Lptr_a - .
  catcher catch_a_absolute, 0x83, 0x20000
  catcher catch_b, 0x9b, .Lptr_b - .
  catcher catch_local, 0x9b, .Lptr_local - .
  catcher catch_all, 0x9b, 0
## 0x1b: pcrel sdata4. 0x03: udata4.
  catcher catch_direct, 0x1b, .Ltypeinfo - .
  catcher catch_direct_again, 0x1b, .Ltypeinfo - .
  catcher catch_direct_other, 0x1b, .Lother_typeinfo - .
  catcher catch_direct_absolute, 0x03, 0x20008

  .data
  .p2align 3
.Lpersonality:
  .quad __gxx_personality_v0
.Lptr_b:
  .quad _ZTI1B
.Lptr_local:
  .quad .Ltypeinfo

## A pointer to a type of another shared object, and two types of this one.
  .section .pinned,"aw",@progbits
.Lptr_a:
  .quad _ZTI1A
.Ltypeinfo:
  .space 16
.Lother_typeinfo:
  .space 16
