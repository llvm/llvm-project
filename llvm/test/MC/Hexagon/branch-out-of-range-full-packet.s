# RUN: not llvm-mc -triple=hexagon -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --implicit-check-not=error: %s

## An out-of-range branch is normally relaxed by adding a constant extender.
## That is impossible when the packet is already full, which must be reported
## as an error rather than crashing.
{ r0 = mpyi(r1,r2)
  r3 = mpyi(r4,r5)
  r6 = add(r7,r8)
  if (p0) jump far }
# CHECK: :[[@LINE-1]]:3: error: branch target out of range and packet is full: value {{-?[0-9]+}} out of range: -65536-65535 when resolving B15_PCREL fixup

## A branch that can never be extended reports the plain range error.
{ if (r0!=#0) jump:t far }
# CHECK: :[[@LINE-1]]:3: error: value {{-?[0-9]+}} out of range: -16384-16383 when resolving B13_PCREL fixup

## A full packet is not the cause when the branch cannot be extended at all.
{ r0 = mpyi(r1,r2)
  r16 = add(r17,r18)
  r6 = add(r7,r8)
  if (r9!=#0) jump:t far }
# CHECK: :[[@LINE-1]]:3: error: value {{-?[0-9]+}} out of range: -16384-16383 when resolving B13_PCREL fixup

## A branch in a packet with a free slot is relaxed and assembles fine.
{ r0 = mpyi(r1,r2)
  if (p0) jump far }

.space 0x20000
far:
  nop
