# RUN: not llvm-mc -triple=hexagon -mcpu=hexagonv71 -mattr=+tinycore -filetype=asm %s 2>%t; FileCheck %s < %t

# Enable the three-slot limit without the v71t fallback to v71.
# A tiny core provides only 3 slots, so these four instructions
# overflow a packet that would fit on a full-size core.

{
  r7 = clrbit(r11,#29)
  r12 = cmp.eq(r2,#0)
  p0 = !cmp.gt(r3,#-1)
  p1 = cmp.eq(r2,r3)
}
# CHECK: error: invalid instruction packet: out of slots: only 3 slots are available in a packet
# The per-instruction notes carry no opcode tag; the printed source line and
# caret ('^') identify the instruction.
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  r7 = clrbit(r11,#29){{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  r12 = cmp.eq(r2,#0){{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  p0 = !cmp.gt(r3,#-1){{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  p1 = cmp.eq(r2,r3){{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
