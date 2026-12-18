# RUN: llvm-mc --verify -filetype=obj -triple=x86_64-windows %s -o /dev/null
# RUN: llvm-mc --verify -filetype=obj -triple=i686-windows %s -o /dev/null

# expected-error@unknown {{relocation must reference a symbol}}
jmp 0x18
0:
jmp 9f - 0b # expected-error:8 {{relocation must reference a symbol}}
call 9f - 0b # expected-error:9 {{relocation must reference a symbol}}
9:
.long 0 - 0b # expected-error:9 {{relocation must reference a symbol}}
