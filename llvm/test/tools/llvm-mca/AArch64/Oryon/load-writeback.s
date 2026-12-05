# RUN: llvm-mca -mtriple=aarch64 -mcpu=oryon-1 -instruction-info -iterations=1 < %s | FileCheck %s --check-prefix=INFO

ldr  x0, [x1, #8]!
ldr  x0, [x1], #8
ldr  w0, [x1, #4]!
ldr  w0, [x1], #4
ldr  b0, [x1, #1]!
ldr  b0, [x1], #1
ldr  h0, [x1, #2]!
ldr  h0, [x1], #2
ldr  s0, [x1, #4]!
ldr  s0, [x1], #4
ldr  d0, [x1, #8]!
ldr  d0, [x1], #8
ldr  q0, [x1, #16]!
ldr  q0, [x1], #16
ldrb w0, [x1, #1]!
ldrb w0, [x1], #1
ldrh w0, [x1, #2]!
ldrh w0, [x1], #2
ldrsb w0, [x1, #1]!
ldrsb x0, [x1], #1
ldrsh w0, [x1, #2]!
ldrsh x0, [x1], #2
ldp  w0, w2, [x1, #8]!
ldp  w0, w2, [x1], #8
ldp  x0, x2, [x1], #16
ldp  s0, s1, [x1, #8]!
ldp  s0, s1, [x1], #8
ldp  d0, d1, [x1, #16]!
ldp  d0, d1, [x1], #16
ldp  q0, q1, [x1, #32]!
ldp  q0, q1, [x1], #32

# INFO:      [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# INFO-NEXT:  2      4     0.25    *                   ldr	x0, [x1, #8]!
# INFO-NEXT:  2      4     0.25    *                   ldr	x0, [x1], #8
# INFO-NEXT:  2      4     0.25    *                   ldr	w0, [x1, #4]!
# INFO-NEXT:  2      4     0.25    *                   ldr	w0, [x1], #4
# INFO-NEXT:  2      4     0.25    *                   ldr	b0, [x1, #1]!
# INFO-NEXT:  2      4     0.25    *                   ldr	b0, [x1], #1
# INFO-NEXT:  2      4     0.25    *                   ldr	h0, [x1, #2]!
# INFO-NEXT:  2      4     0.25    *                   ldr	h0, [x1], #2
# INFO-NEXT:  2      4     0.25    *                   ldr	s0, [x1, #4]!
# INFO-NEXT:  2      4     0.25    *                   ldr	s0, [x1], #4
# INFO-NEXT:  2      4     0.25    *                   ldr	d0, [x1, #8]!
# INFO-NEXT:  2      4     0.25    *                   ldr	d0, [x1], #8
# INFO-NEXT:  2      4     0.25    *                   ldr	q0, [x1, #16]!
# INFO-NEXT:  2      4     0.25    *                   ldr	q0, [x1], #16
# INFO-NEXT:  2      4     0.25    *                   ldrb	w0, [x1, #1]!
# INFO-NEXT:  2      4     0.25    *                   ldrb	w0, [x1], #1
# INFO-NEXT:  2      4     0.25    *                   ldrh	w0, [x1, #2]!
# INFO-NEXT:  2      4     0.25    *                   ldrh	w0, [x1], #2
# INFO-NEXT:  2      4     0.25    *                   ldrsb	w0, [x1, #1]!
# INFO-NEXT:  2      4     0.25    *                   ldrsb	x0, [x1], #1
# INFO-NEXT:  2      4     0.25    *                   ldrsh	w0, [x1, #2]!
# INFO-NEXT:  2      4     0.25    *                   ldrsh	x0, [x1], #2
# INFO-NEXT:  3      5     0.25    *                   ldp	w0, w2, [x1, #8]!
# INFO-NEXT:  3      5     0.25    *                   ldp	w0, w2, [x1], #8
# INFO-NEXT:  3      5     0.25    *                   ldp	x0, x2, [x1], #16
# INFO-NEXT:  3      5     0.25    *                   ldp	s0, s1, [x1, #8]!
# INFO-NEXT:  3      5     0.25    *                   ldp	s0, s1, [x1], #8
# INFO-NEXT:  3      5     0.25    *                   ldp	d0, d1, [x1, #16]!
# INFO-NEXT:  3      5     0.25    *                   ldp	d0, d1, [x1], #16
# INFO-NEXT:  3      5     0.25    *                   ldp	q0, q1, [x1, #32]!
# INFO-NEXT:  3      5     0.25    *                   ldp	q0, q1, [x1], #32
