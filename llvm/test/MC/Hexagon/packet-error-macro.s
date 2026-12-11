# Check error recovery for an unavailable instruction expanded from a macro
# inside a packet. Skipping the packet must stop at the end of the macro
# expansion instead of looping forever while looking for a closing brace.
# RUN: not llvm-mc -triple=hexagon -mcpu=hexagonv68 -filetype=asm %s 2>&1 | FileCheck %s
# CHECK: error: invalid instruction

.macro X register
\register = VMEM(R0++M0)
.endm

{
    X V8
    VSHUFF(V0, V2, R9)
}
