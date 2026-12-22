# RUN: not llvm-mc -triple=hexagon -mv71 -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --implicit-check-not=error: %s
# RUN: not llvm-mc -triple=hexagon -mv68 -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --implicit-check-not=error: %s
# RUN: llvm-mc -triple=hexagon -mv73 -filetype=obj %s -o /dev/null 2>&1 \
# RUN:   | FileCheck --allow-empty --check-prefix=V73 %s

## Before v73 the pause immediate is limited to 8 bits; v73 extends it to 10.

pause(#1)
pause(#255)
pause(#256)
# CHECK: :[[@LINE-1]]:1: error: invalid operand for instruction
# CHECK: :[[@LINE-2]]:1: note: 'pause' has an immediate range of 8 bits on v71 and older
pause(#1+255)
# CHECK: :[[@LINE-1]]:1: error: invalid operand for instruction
# CHECK: :[[@LINE-2]]:1: note: 'pause' has an immediate range of 8 bits on v71 and older
pause(#1023)
# CHECK: :[[@LINE-1]]:1: error: invalid operand for instruction
# CHECK: :[[@LINE-2]]:1: note: 'pause' has an immediate range of 8 bits on v71 and older

# V73-NOT: error:
