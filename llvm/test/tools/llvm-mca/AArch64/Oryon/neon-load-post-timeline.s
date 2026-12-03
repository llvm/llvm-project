# RUN: llvm-mca -mtriple=aarch64 -mcpu=oryon-1 -timeline -iterations=1 -resource-pressure=0 -summary-view=0 -instruction-info=0 < %s | FileCheck %s

ld1  { v4.16b }, [x5], #16
add  x6, x5, #1
fadd v5.4s, v4.4s, v4.4s

# CHECK:      Timeline view:
# CHECK-NEXT:                     0
# CHECK-NEXT: Index     0123456789
# CHECK-EMPTY:
# CHECK-NEXT: [0,0]     DeeeeeER  .   ld1	{ v4.16b }, [x5], #16
# CHECK-NEXT: [0,1]     D=eE---R  .   add	x6, x5, #1
# CHECK-NEXT: [0,2]     D=====eeeER   fadd	v5.4s, v4.4s, v4.4s
