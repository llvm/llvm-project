// RUN: llvm-mc -triple x86_64-unknown-unknown -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s
// RUN: llvm-mc -triple x86_64-unknown-unknown -x86-asm-syntax=intel -output-asm-variant=1 %s \
// RUN:   | llvm-mc -triple x86_64-unknown-unknown -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding \
// RUN:   | FileCheck %s
// RUN: not llvm-mc -triple x86_64-unknown-unknown -x86-asm-syntax=intel --defsym=ERR=1 -filetype=null %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ERR

// In Intel syntax, the operand size of these instructions is the default
// operand size of the mode, or a w, d or q suffix on the mnemonic gives it, as
// in GNU as. The output gives an operand size that is not the default with the
// suffix, so it assembles back to the same instruction.

.code16
// CHECK: ret # encoding: [0xc3]
ret
// CHECK: ret 8 # encoding: [0xc2,0x08,0x00]
ret 8
// CHECK: ret # encoding: [0xc3]
retw
// CHECK: retd # encoding: [0x66,0xc3]
retd
// CHECK: retd 8 # encoding: [0x66,0xc2,0x08,0x00]
retd 8
// CHECK: ret # encoding: [0xc3]
retn
// CHECK: retf # encoding: [0xcb]
retf
// CHECK: retf 8 # encoding: [0xca,0x08,0x00]
retf 8
// CHECK: retf # encoding: [0xcb]
lret
// CHECK: retf # encoding: [0xcb]
retfw
// CHECK: retfd # encoding: [0x66,0xcb]
retfd
// CHECK: retfd 8 # encoding: [0x66,0xca,0x08,0x00]
retfd 8
// CHECK: iret # encoding: [0xcf]
iret
// CHECK: iret # encoding: [0xcf]
iretw
// CHECK: iretd # encoding: [0x66,0xcf]
iretd
// CHECK: pushf # encoding: [0x9c]
pushf
// CHECK: pushf # encoding: [0x9c]
pushfw
// CHECK: pushfd # encoding: [0x66,0x9c]
pushfd
// CHECK: popf # encoding: [0x9d]
popf
// CHECK: popf # encoding: [0x9d]
popfw
// CHECK: popfd # encoding: [0x66,0x9d]
popfd
// CHECK: push es # encoding: [0x06]
push es
// CHECK: push es # encoding: [0x06]
pushw es
// CHECK: pushd es # encoding: [0x66,0x06]
pushd es
// CHECK: pop ds # encoding: [0x1f]
pop ds
// CHECK: pop ds # encoding: [0x1f]
popw ds
// CHECK: popd ds # encoding: [0x66,0x1f]
popd ds
// CHECK: push fs # encoding: [0x0f,0xa0]
push fs
// CHECK: pushd fs # encoding: [0x66,0x0f,0xa0]
pushd fs
// CHECK: pop gs # encoding: [0x0f,0xa9]
pop gs
// CHECK: popd gs # encoding: [0x66,0x0f,0xa9]
popd gs
// CHECK: push 8 # encoding: [0x6a,0x08]
push 8
// CHECK: push 4660 # encoding: [0x68,0x34,0x12]
push 0x1234
// CHECK: push 8 # encoding: [0x6a,0x08]
push word ptr 8
// CHECK: pushd 8 # encoding: [0x66,0x6a,0x08]
push dword ptr 8
// CHECK: pushd 74565 # encoding: [0x66,0x68,0x45,0x23,0x01,0x00]
push dword ptr 0x12345
// CHECK: push 8 # encoding: [0x6a,0x08]
pushw 8
// CHECK: pushd 8 # encoding: [0x66,0x6a,0x08]
pushd 8
// CHECK: push offset ext # encoding: [0x6a,A]
push offset ext
// CHECK: pushd offset ext # encoding: [0x66,0x6a,A]
pushd offset ext
// CHECK: call ext # encoding: [0xe8,A,A]
call ext
// CHECK: call ext # encoding: [0xe8,A,A]
callw ext
// CHECK: calld ext # encoding: [0x66,0xe8,A,A,A,A]
calld ext

.code32
// CHECK: ret # encoding: [0xc3]
ret
// CHECK: ret 8 # encoding: [0xc2,0x08,0x00]
ret 8
// CHECK: retw # encoding: [0x66,0xc3]
retw
// CHECK: retw 8 # encoding: [0x66,0xc2,0x08,0x00]
retw 8
// CHECK: ret # encoding: [0xc3]
retd
// CHECK: retf # encoding: [0xcb]
retf
// CHECK: retfw # encoding: [0x66,0xcb]
retfw
// CHECK: retfw 8 # encoding: [0x66,0xca,0x08,0x00]
retfw 8
// CHECK: retf # encoding: [0xcb]
retfd
// CHECK: retf # encoding: [0xcb]
lret
// CHECK: iretd # encoding: [0xcf]
iret
// CHECK: iretw # encoding: [0x66,0xcf]
iretw
// CHECK: iretd # encoding: [0xcf]
iretd
// CHECK: pushfd # encoding: [0x9c]
pushf
// CHECK: pushfw # encoding: [0x66,0x9c]
pushfw
// CHECK: pushfd # encoding: [0x9c]
pushfd
// CHECK: popfd # encoding: [0x9d]
popf
// CHECK: popfw # encoding: [0x66,0x9d]
popfw
// CHECK: popfd # encoding: [0x9d]
popfd
// CHECK: push cs # encoding: [0x0e]
push cs
// CHECK: pushw cs # encoding: [0x66,0x0e]
pushw cs
// CHECK: push cs # encoding: [0x0e]
pushd cs
// CHECK: push ss # encoding: [0x16]
push ss
// CHECK: pop ss # encoding: [0x17]
pop ss
// CHECK: popw ss # encoding: [0x66,0x17]
popw ss
// CHECK: push gs # encoding: [0x0f,0xa8]
push gs
// CHECK: pushw gs # encoding: [0x66,0x0f,0xa8]
pushw gs
// CHECK: pop gs # encoding: [0x0f,0xa9]
pop gs
// CHECK: popw gs # encoding: [0x66,0x0f,0xa9]
popw gs
// CHECK: push 8 # encoding: [0x6a,0x08]
push 8
// CHECK: push 74565 # encoding: [0x68,0x45,0x23,0x01,0x00]
push 0x12345
// CHECK: pushw 8 # encoding: [0x66,0x6a,0x08]
push word ptr 8
// CHECK: pushw 4660 # encoding: [0x66,0x68,0x34,0x12]
push word ptr 0x1234
// CHECK: push 8 # encoding: [0x6a,0x08]
push dword ptr 8
// CHECK: pushw 8 # encoding: [0x66,0x6a,0x08]
pushw 8
// CHECK: push 8 # encoding: [0x6a,0x08]
pushd 8
// CHECK: push offset ext # encoding: [0x6a,A]
push offset ext
// CHECK: pushw offset ext # encoding: [0x66,0x6a,A]
push word ptr offset ext
// CHECK: pushw offset ext # encoding: [0x66,0x6a,A]
pushw offset ext
// CHECK: call ext # encoding: [0xe8,A,A,A,A]
call ext
// CHECK: callw ext # encoding: [0x66,0xe8,A,A]
callw ext
// CHECK: call ext # encoding: [0xe8,A,A,A,A]
calld ext

.code64
// CHECK: ret # encoding: [0xc3]
ret
// CHECK: ret 8 # encoding: [0xc2,0x08,0x00]
ret 8
// CHECK: retw # encoding: [0x66,0xc3]
retw
// CHECK: ret # encoding: [0xc3]
retq
// CHECK: retf # encoding: [0xcb]
retf
// CHECK: retfw # encoding: [0x66,0xcb]
retfw
// CHECK: retf # encoding: [0xcb]
retfd
// CHECK: retfq # encoding: [0x48,0xcb]
retfq
// CHECK: retf # encoding: [0xcb]
lret
// CHECK: iretd # encoding: [0xcf]
iret
// CHECK: iretw # encoding: [0x66,0xcf]
iretw
// CHECK: iretd # encoding: [0xcf]
iretd
// CHECK: iretq # encoding: [0x48,0xcf]
iretq
// CHECK: pushfq # encoding: [0x9c]
pushf
// CHECK: pushfw # encoding: [0x66,0x9c]
pushfw
// CHECK: pushfq # encoding: [0x9c]
pushfq
// CHECK: popfq # encoding: [0x9d]
popf
// CHECK: popfw # encoding: [0x66,0x9d]
popfw
// CHECK: popfq # encoding: [0x9d]
popfq
// CHECK: push fs # encoding: [0x0f,0xa0]
push fs
// CHECK: pushw fs # encoding: [0x66,0x0f,0xa0]
pushw fs
// CHECK: push fs # encoding: [0x0f,0xa0]
pushq fs
// CHECK: pop gs # encoding: [0x0f,0xa9]
pop gs
// CHECK: popw gs # encoding: [0x66,0x0f,0xa9]
popw gs
// CHECK: pop gs # encoding: [0x0f,0xa9]
popq gs
// CHECK: push 8 # encoding: [0x6a,0x08]
push 8
// CHECK: push 74565 # encoding: [0x68,0x45,0x23,0x01,0x00]
push 0x12345
// CHECK: pushw 8 # encoding: [0x66,0x6a,0x08]
push word ptr 8
// CHECK: pushw 8 # encoding: [0x66,0x6a,0x08]
pushw 8
// CHECK: push 8 # encoding: [0x6a,0x08]
pushq 8
// CHECK: push offset ext # encoding: [0x6a,A]
push offset ext
// CHECK: pushw offset ext # encoding: [0x66,0x6a,A]
pushw offset ext
// CHECK: call ext # encoding: [0xe8,A,A,A,A]
call ext
// CHECK: call ext # encoding: [0xe8,A,A,A,A]
callq ext

.ifdef ERR
.code16
// ERR: :[[#@LINE+1]]:1: error: instruction requires: 64-bit mode
retq
// ERR: :[[#@LINE+1]]:1: error: instruction requires: 64-bit mode
pushq 8
// ERR: :[[#@LINE+1]]:1: error: instruction requires: 64-bit mode
callq ext
.code64
// ERR: :[[#@LINE+1]]:1: error: instruction requires: Not 64-bit mode
retd
// ERR: :[[#@LINE+1]]:1: error: instruction requires: Not 64-bit mode
pushd 8
// ERR: :[[#@LINE+1]]:1: error: instruction requires: Not 64-bit mode
pushd fs
// ERR: :[[#@LINE+1]]:1: error: invalid operand for instruction
push es
// ERR: :[[#@LINE+1]]:1: error: invalid operand for instruction
pop ds
.endif
