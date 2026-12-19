## In 64-bit mode, a near call or jmp through a 16-bit register or memory
## operand has a 16-bit operand size, as in the GNU tools.

# RUN: llvm-mc -triple x86_64 --show-encoding %s | FileCheck %s
# RUN: llvm-mc -triple x86_64 -output-asm-variant=1 %s | \
# RUN:   llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=0 \
# RUN:     --show-encoding | FileCheck %s

# CHECK: callw *%ax # encoding: [0x66,0xff,0xd0]
callw *%ax
# CHECK: callw *%ax # encoding: [0x66,0xff,0xd0]
call *%ax
# CHECK: callw *%r8w # encoding: [0x66,0x41,0xff,0xd0]
callw *%r8w
# CHECK: callw *(%rax) # encoding: [0x66,0xff,0x10]
callw *(%rax)
# CHECK: callw *8(%rsp) # encoding: [0x66,0xff,0x54,0x24,0x08]
callw *8(%rsp)
# CHECK: jmpw *%ax # encoding: [0x66,0xff,0xe0]
jmpw *%ax
# CHECK: jmpw *%ax # encoding: [0x66,0xff,0xe0]
jmp *%ax
# CHECK: jmpw *(%rax) # encoding: [0x66,0xff,0x20]
jmpw *(%rax)

.intel_syntax noprefix

# CHECK: callw *%ax # encoding: [0x66,0xff,0xd0]
call ax
# CHECK: callw *(%rax) # encoding: [0x66,0xff,0x10]
call word ptr [rax]
# CHECK: jmpw *%ax # encoding: [0x66,0xff,0xe0]
jmp ax
# CHECK: jmpw *(%rax) # encoding: [0x66,0xff,0x20]
jmp word ptr [rax]
