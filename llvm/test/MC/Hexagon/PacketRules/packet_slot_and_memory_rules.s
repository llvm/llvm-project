# RUN: not llvm-mc -triple=hexagon -mv73 -mhvx -mattr=+zreg -filetype=asm %s 2>%t; \
# RUN:   FileCheck %s --implicit-check-not=error: < %t

## Two HVX vector loads cannot share a packet (single CVI_LD port).
{
  v0 = vmem(r0+#0)
  v1 = vmem(r2+#1)
}
# CHECK: error: invalid instruction packet: more than one HVX vector load

## Two HVX Z-register loads cannot share a packet (single CVI_ZW port).
{
  z = vmem(r0)
  z = vmem(r1)
}
# CHECK: error: invalid instruction packet: more than one HVX Z-register load

## Two HVX vector stores cannot share a packet (single vector-store port).
{
  vmem(r0+#0) = v1
  vmem(r2+#1) = v3
}
# CHECK: error: invalid instruction packet: more than one HVX vector store

## Two slot-0-only loads cannot share a packet.
## Unaligned vector loads (vmemu) execute in slot 0 (and also reserve slot 1).
{
  v0 = vmemu(r0)
  v1 = vmemu(r2)
}
# CHECK: error: invalid instruction packet: more than one load requires slot 0

## Same rule for scalar slot-0-only loads: two dcfetch instructions.
{
  dcfetch(r4+#0)
  dcfetch(r5+#0)
}
# CHECK: error: invalid instruction packet: more than one load requires slot 0

## A dcfetch and a dealloc_return are also both slot-0-only loads.
{
  dcfetch(r4+#0)
  r1:0 = dealloc_return(r29):raw
}
# CHECK: error: invalid instruction packet: more than one load requires slot 0

## Two new-value stores are both slot-0-only; the transfers provide the
## new-value producers.
{
  r1 = #1
  r2 = #2
  memw(r10+#0) = r1.new
  memw(r11+#0) = r2.new
}
# CHECK: error: invalid instruction packet: more than one store requires slot 0

## Five slot-consuming instructions exceed the four slots of a full-size
## packet. Duplexing packs two of these transfers into
## a single instruction that still consumes two slots.
{
  r0 = r1
  r2 = r3
  r4 = r5
  r6 = r7
  r8 = r9
}
# CHECK: error: invalid instruction packet: out of slots: only 4 slots are available in a packet
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  r2 = r3{{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  r4 = r5{{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
# CHECK: note: this instruction uses 1 slot
# CHECK-NEXT: {{^}}  r8 = r9{{$}}
# CHECK-NEXT: {{^}}  ^{{$}}
# CHECK: note: this duplex packs 2 sub-instructions and uses 2 slots
# CHECK-NEXT: {{^}}  r6 = r7{{$}}
# CHECK-NEXT: {{^}}  ^{{$}}

## A packet can hold at most HEXAGON_PACKET_SIZE (4) encoding words. These
## vector loads cannot be compounded or duplexed, so five of them overflow the
## encoding-word limit rather than the slot budget.
{
  v0 = vmem(r0+#0)
  v1 = vmem(r1+#1)
  v2 = vmem(r2+#2)
  v3 = vmem(r3+#3)
  v4 = vmem(r4+#4)
}
# CHECK: error: invalid instruction packet: out of slots
