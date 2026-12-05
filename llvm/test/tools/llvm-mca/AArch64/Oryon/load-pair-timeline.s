# RUN: llvm-mca -mtriple=aarch64 -mcpu=oryon-1 -mattr=+pauth -timeline -iterations=1 -resource-pressure=0 -summary-view=0 < %s | FileCheck %s

ldp   x0, x1, [x2, #16]
add   x3, x0, #1
add   x4, x1, #1

ldraa x5, [x6, #8]!
add   x7, x6, #1

# CHECK:      Timeline view:
# CHECK-NEXT: Index     0123456789
# CHECK-EMPTY:
# CHECK-NEXT: [0,0]     DeeeeeER .   ldp	x0, x1, [x2, #16]
# CHECK-NEXT: [0,1]     D====eER .   add	x3, x0, #1
# CHECK-NEXT: [0,2]     D=====eER.   add	x4, x1, #1
# CHECK-NEXT: [0,3]     DeeeeeeeER   ldraa	x5, [x6, #8]!
# CHECK-NEXT: [0,4]     D=eE-----R   add	x7, x6, #1
