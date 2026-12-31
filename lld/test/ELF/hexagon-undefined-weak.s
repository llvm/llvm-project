# REQUIRES: hexagon
# RUN: llvm-mc -filetype=obj -triple=hexagon-unknown-elf %s -o %t.o
# RUN: ld.lld %t.o -o %t
# RUN: llvm-objdump -d --no-show-raw-insn %t | FileCheck %s
# RUN: ld.lld -Ttext=0xa0000000 %t.o -o %t.far
# RUN: llvm-objdump -d --no-show-raw-insn %t.far | FileCheck --check-prefix=FAR %s

## Undefined weak branch targets resolve to address zero.  Verify that
## no thunks are created when zero is in branch range and that branches
## encode without error.

.weak undefined_weak
.globl _start
.type _start, @function
_start:
  ## Simple call -- single-word packet.
  call undefined_weak

  ## Call in a two-word packet with an ALU op.
  { r0 = #0
    call undefined_weak }

  jumpr r31

## All branches target address zero.
# CHECK:       <_start>:
# CHECK-NEXT:  { call 0x0 <undefined_weak> }
# CHECK-NEXT:  { call 0x0 <undefined_weak>
# CHECK-NEXT:    r0 = #0x0 }
# CHECK-NEXT:  { jumpr r31 }
# CHECK-NOT:   __hexagon_thunk

## Out of branch range of zero, branches go through a thunk to zero.
# FAR:       <_start>:
# FAR-NEXT:  { call 0x[[#%x,THUNK:]] <__hexagon_thunk_undefined_weak_from_.text.thunk> }
# FAR-NEXT:  { call 0x[[#THUNK]] <__hexagon_thunk_undefined_weak_from_.text.thunk>
# FAR-NEXT:    r0 = #0x0 }
# FAR-NEXT:  { jumpr r31 }
# FAR:       <__hexagon_thunk_undefined_weak_from_.text.thunk>:
# FAR-NEXT:  { immext(#{{.*}})
# FAR-NEXT:    jump 0x0 <undefined_weak> }
