# RUN: llvm-mca -mtriple=aarch64 -mcpu=oryon-1 -timeline -iterations=1 -resource-pressure=0 < %s | FileCheck %s

ldr x0, [x1, #8]!
add x2, x1, #1
add x3, x0, #1

ldp x4, x5, [x6], #16
add x7, x6, #1
add x8, x5, #1

# CHECK:      Timeline view:
# CHECK-NEXT: Index     012345678
# CHECK-EMPTY:
# CHECK-NEXT: [0,0]     DeeeeER .   ldr	x0, [x1, #8]!
# CHECK-NEXT: [0,1]     D=eE--R .   add	x2, x1, #1
# CHECK-NEXT: [0,2]     D====eER.   add	x3, x0, #1
# CHECK-NEXT: [0,3]     DeeeeeER.   ldp	x4, x5, [x6], #16
# CHECK-NEXT: [0,4]     D=eE---R.   add	x7, x6, #1
# CHECK-NEXT: [0,5]     D=====eER   add	x8, x5, #1
