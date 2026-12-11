# RUN: not llvm-mc -triple=hexagon -mv73 -mhvx -filetype=asm %s 2>&1 \
# RUN:   | FileCheck --implicit-check-not=error: %s

## vhist uses every HVX resource, so it cannot share a packet with another
## HVX instruction that needs a resource.
{ vhist; V0=vmem(R0+#0) }
# CHECK: error: invalid instruction packet: HVX resource use violation
# CHECK: note: Instruction utilizes HVX resources: (xlane,shift,mpy0,mpy1)
# CHECK: note: Instruction utilizes HVX resources: (xlane) or (shift) or (mpy0) or (mpy1)

## Double-vector ALU instructions need either resource pair.
{ V3:2=vcombine(V1,V0); V5:4=vcombine(V1,V0); V0=vmem(R0+#0) }
# CHECK: error: invalid instruction packet: HVX resource use violation
# CHECK: note: Instruction utilizes HVX resources: (xlane,shift) or (mpy0,mpy1)
# CHECK: note: Instruction utilizes HVX resources: (xlane,shift) or (mpy0,mpy1)
# CHECK: note: Instruction utilizes HVX resources: (xlane) or (shift) or (mpy0) or (mpy1)

## Only one instruction can use the shift resource.
{ V0.h=vpopcount(V0.h); V1.h=vpopcount(V0.h) }
# CHECK: error: invalid instruction packet: HVX resource use violation
# CHECK: note: Instruction utilizes HVX resources: (shift)
# CHECK: note: Instruction utilizes HVX resources: (shift)
