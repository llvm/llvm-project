# RUN: llvm-mc --verify -filetype=obj -triple=x86_64 %s -o /dev/null

0:
jmp undef - . # expected-error:11 {{unsupported symbol difference in PC-relative operand}}
call undef - 0b # expected-error:12 {{unsupported symbol difference in PC-relative operand}}
jmp data - 0b # expected-error:10 {{unsupported symbol difference in PC-relative operand}}
leaq undef - 0b(%rip), %rax # expected-error:12 {{unsupported symbol difference in PC-relative operand}}

.data
data:
