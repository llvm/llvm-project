# RUN: llvm-mca -mtriple=aarch64 -mcpu=oryon-1 -mattr=+pauth -instruction-info -iterations=1 < %s | FileCheck %s --check-prefix=INFO

ldp   x0, x1, [x2, #16]
ldp   w0, w1, [x2, #8]
ldpsw x0, x1, [x2, #8]
ldp   s0, s1, [x2, #8]
ldp   d0, d1, [x2, #16]
ldp   q0, q1, [x2, #32]
ldnp  x0, x1, [x2, #16]
ldnp  q0, q1, [x2, #32]
ldraa x0, [x1, #8]
ldraa x0, [x1, #8]!
ldrab x0, [x1, #8]
ldrab x0, [x1, #8]!

# INFO:      [1]    [2]    [3]    [4]    [5]    [6]    Instructions:
# INFO-NEXT:  2      5     0.25    *                   ldp	x0, x1, [x2, #16]
# INFO-NEXT:  2      5     0.25    *                   ldp	w0, w1, [x2, #8]
# INFO-NEXT:  2      5     0.25    *                   ldpsw	x0, x1, [x2, #8]
# INFO-NEXT:  2      5     0.25    *                   ldp	s0, s1, [x2, #8]
# INFO-NEXT:  2      5     0.25    *                   ldp	d0, d1, [x2, #16]
# INFO-NEXT:  2      5     0.25    *                   ldp	q0, q1, [x2, #32]
# INFO-NEXT:  2      5     0.25    *                   ldnp	x0, x1, [x2, #16]
# INFO-NEXT:  2      5     0.25    *                   ldnp	q0, q1, [x2, #32]
# INFO-NEXT:  3      7     1.00    *             U     ldraa	x0, [x1, #8]
# INFO-NEXT:  4      7     1.00    *             U     ldraa	x0, [x1, #8]!
# INFO-NEXT:  3      7     1.00    *             U     ldrab	x0, [x1, #8]
# INFO-NEXT:  4      7     1.00    *             U     ldrab	x0, [x1, #8]!
