## The trap number of Tcc is an 8-bit field. Reject a value that does not fit
## instead of truncating it. A trap number added to a register may be negative,
## one on its own may not.
# RUN: not llvm-mc -triple=sparc %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparcv9 %s --defsym V9=1 -o /dev/null 2>&1 | FileCheck %s --check-prefixes=CHECK,V9 --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparcv9 -filetype=obj %s --defsym LATE=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=LATE --implicit-check-not=error:

.ifndef LATE
# CHECK: [[#@LINE+1]]:4: error: trap number must be in the range [0, 255]
ta 256
# CHECK: [[#@LINE+1]]:4: error: trap number must be in the range [0, 255]
ta -1
# CHECK: [[#@LINE+1]]:10: error: trap number must be in the range [-128, 255]
ta %g1 + 0x100
# CHECK: [[#@LINE+1]]:8: error: trap number must be in the range [-128, 255]
ta %g1 - 0x81
.ifdef V9
# V9: [[#@LINE+1]]:11: error: trap number must be in the range [0, 255]
tne %xcc, 300
# V9: [[#@LINE+1]]:11: error: trap number must be in the range [0, 255]
tne %xcc, -1
# V9: [[#@LINE+1]]:17: error: trap number must be in the range [-128, 255]
tne %xcc, %g1 + 256
.endif
.endif

## A trap number known only after encoding is checked too.
.ifdef LATE
a:
ta b - a
# LATE: [[#@LINE+1]]:6: error: trap number must be in the range [0, 255]
ta c - a
b = a + 255
c = a + 256
.endif
