# RUN: not llvm-mc --mattr=+hmx -triple=hexagon --mcpu=hexagonv83 %s 2>&1 | \
# RUN:   FileCheck %s

# Check that the "2" and "xN" parts of ":2x1" and ":2x" must be contiguous.

# CHECK: :[[@LINE+1]]:16: error: invalid operand for instruction
cvt.uh=acc(r0):2 x1:sc0
# CHECK: :[[@LINE+1]]:16: error: invalid operand for instruction
cvt.uh=acc(r0):2,x1:sc0
# CHECK: :[[@LINE+1]]:16: error: invalid operand for instruction
cvt.uh=acc(r0):2,,x1:sc0
# CHECK: :[[@LINE+1]]:23: error: invalid operand for instruction
weight.n=mxmem(r0,r0):2 x
