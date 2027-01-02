# RUN: not llvm-mc -triple avr -mcpu=avrtiny %s 2>&1 \
# RUN:     | FileCheck -check-prefix=AVRTINY %s
# RUN: not llvm-mc -triple avr -mcpu=avr2 %s 2>&1 \
# RUN:     | FileCheck -check-prefix=AVR2 %s

# AVRTINY: :[[#@LINE+1]]:{{.*}} error: invalid register on avrtiny
mov r0, r16

# AVRTINY: :[[#@LINE+1]]:{{.*}} error: invalid register on avrtiny
mov 1, r16

# AVR2: :[[#@LINE+1]]:{{.*}} error: invalid operand for instruction
ldi r1, 15

# AVR2: :[[#@LINE+1]]:{{.*}} error: instruction requires a CPU feature not currently enabled
lpm r8, Z+

## Extra immediate operands in 0..15 should not be diagnosed as invalid
## registers on avrtiny when matching against InvalidMatchClass.
# AVRTINY: :[[#@LINE+2]]:{{.*}} error: invalid operand for instruction
# AVR2: :[[#@LINE+1]]:{{.*}} error: invalid operand for instruction
ret 0

# AVRTINY: :[[#@LINE+2]]:{{.*}} error: invalid operand for instruction
# AVR2:    :[[#@LINE+1]]:{{.*}} error: invalid operand for instruction
ldi r16, 0, 0
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected a register
ldd r24, 0x100
# AVR2: :[[#@LINE+1]]:{{.*}} error: invalid hexadecimal number
ldd r24, Y+0x
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected Y or Z as base register
ldd r24, r28+5
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected Y or Z as base register
ldd r24, X+22
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected offset in range [0, 63]
ldd r24, Y+97
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected offset in range [0, 63]
std Z+64, r24
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected offset in range [0, 63]
ldd r24, Z+256
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected offset in range [0, 63]
ldd r24, Z+300
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected offset in range [0, 63]
std Z-30, r24
# AVR2: :[[#@LINE+1]]:{{.*}} error: expected offset in range [0, 63]
ldd r24, Z-300
