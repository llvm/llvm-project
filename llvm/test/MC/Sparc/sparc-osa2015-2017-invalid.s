! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+osa2015,+osa2017,+fpcmpshl,+onaddsub,+xmpmul,+dictunp -show-encoding 2>&1 | FileCheck %s --implicit-check-not=error:

!! The second and fourth operands are the same register.
! CHECK: :[[#@LINE+1]]:28: error: operand must be the same register as the destination register
faligndata %g0, %f62, %f4, %f60

!! The immediate offset is 10 bits.
! CHECK: :[[#@LINE+1]]:12: error: invalid operand for instruction
ldmsh [%g1+512], %g3
! CHECK: :[[#@LINE+1]]:15: error: invalid operand for instruction
stmx %g3, [%g1-513]

!! The ASI forms only take [reg+reg] addresses.
! CHECK: :[[#@LINE+1]]:13: error: invalid operand for instruction
ldmsha [%g1+5] %asi, %g2
! CHECK: :[[#@LINE+1]]:17: error: invalid operand for instruction
stmxa %g2, [%g1+5] %asi

!! rs2 must be one of %f48-%f62.
! CHECK: :[[#@LINE+1]]:20: error: invalid operand for instruction
fpcmpule8shl %f32, %f46, 0, %g1

!! The immediate is 2 bits.
! CHECK: :[[#@LINE+1]]:26: error: invalid operand for instruction
fpcmpule8shl %f32, %f48, 4, %g1

!! The registers must be multiples of 8.
! CHECK: :[[#@LINE+1]]:7: error: invalid operand for instruction
onadd %f2, %f8, %f16
! CHECK: :[[#@LINE+1]]:12: error: invalid operand for instruction
onadd %f0, %f12, %f16
! CHECK: :[[#@LINE+1]]:17: error: invalid operand for instruction
onadd %f0, %f8, %f20

!! The immediates are 5 bits.
! CHECK: :[[#@LINE+1]]:8: error: invalid operand for instruction
xmpmul 32
! CHECK: :[[#@LINE+1]]:18: error: invalid operand for instruction
dictunpack %f32, 32, %f34
! CHECK: :[[#@LINE+1]]:18: error: invalid operand for instruction
dictunpack %f32, -1, %f34
