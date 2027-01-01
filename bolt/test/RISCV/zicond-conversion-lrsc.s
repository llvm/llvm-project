# REQUIRES: system-linux

# The Zalrsc forward progress guarantee excludes Zicond instructions both
# between LR and SC and on the path that retries a failed SC.

# RUN: llvm-mc -triple=riscv64 -mattr=+a,+zicond -filetype=obj %s -o %t.o
# RUN: link_fdata %s %t.o %t.fdata --nmtool=llvm-nm
# RUN: llvm-strip --strip-unneeded %t.o
# RUN: ld.lld --emit-relocs %t.o -o %t.exe
# RUN: llvm-bolt %t.exe --data=%t.fdata --lite=0 --verify-cfg \
# RUN:   --riscv-zicond-conversion -o %t.bolt | FileCheck %s --check-prefix=STATS
# RUN: llvm-objdump -d --section=.text --mattr=+a,+zicond --no-show-raw-insn \
# RUN:   %t.bolt | FileCheck %s

# STATS: RISC-V Zicond conversion: converted 1 regions with dynamic execution count 100

.attribute arch, "rv64i2p1_a2p1_zicond1p0"
.text
.globl _start
.type _start, @function
_start:
  .reloc _start, R_RISCV_NONE
  li a0, 0
  li a7, 93
  ecall
.size _start, .-_start

# LR and the candidate branch are in the same block.
.globl atomic_clear
.type atomic_clear, @function
atomic_clear:
# CHECK-LABEL: <atomic_clear>:
# CHECK: lr.d.aq
# CHECK-NEXT: {{.*}}bnez a1,
# CHECK-NEXT: {{.*}}li t0, 0x0
# CHECK-NEXT: {{.*}}sc.d.rl
.Lretry_d:
  lr.d.aq t0, (a0)
branch:
  bnez a1, store
clear:
  li t0, 0
store:
  sc.d.rl t1, t0, (a0)
back:
  bnez t1, .Lretry_d
done:
  ret
.size atomic_clear, .-atomic_clear
# FDATA: 0 [unknown] 0 1 atomic_clear 0 0 90
# FDATA: 1 atomic_clear #branch# 1 atomic_clear #store# 20 50
# FDATA: 1 atomic_clear #branch# 1 atomic_clear #clear# 0 50
# FDATA: 1 atomic_clear #back# 1 atomic_clear 0 0 10
# FDATA: 1 atomic_clear #back# 1 atomic_clear #done# 0 90

# The candidate block contains neither LR nor SC.
.globl atomic_split
.type atomic_split, @function
atomic_split:
# CHECK-LABEL: <atomic_split>:
# CHECK: lr.w
# CHECK: bnez a1,
# CHECK-NEXT: {{.*}}li t0, 0x0
# CHECK-NEXT: {{.*}}sc.w
.Lretry_w:
  lr.w t0, (a0)
skip:
  beqz t0, store_w
branch_w:
  bnez a1, store_w
clear_w:
  li t0, 0
store_w:
  sc.w t1, t0, (a0)
back_w:
  bnez t1, .Lretry_w
done_w:
  ret
.size atomic_split, .-atomic_split
# FDATA: 0 [unknown] 0 1 atomic_split 0 0 90
# FDATA: 1 atomic_split #skip# 1 atomic_split #store_w# 0 10
# FDATA: 1 atomic_split #skip# 1 atomic_split #branch_w# 0 90
# FDATA: 1 atomic_split #branch_w# 1 atomic_split #store_w# 20 45
# FDATA: 1 atomic_split #branch_w# 1 atomic_split #clear_w# 0 45
# FDATA: 1 atomic_split #back_w# 1 atomic_split 0 0 10
# FDATA: 1 atomic_split #back_w# 1 atomic_split #done_w# 0 90

# The conditional clear executes only after SC fails.
.globl retry_clear
.type retry_clear, @function
retry_clear:
# CHECK-LABEL: <retry_clear>:
# CHECK: sc.d
# CHECK: bnez a2,
# CHECK-NEXT: {{.*}}li a1, 0x0
.Lretry:
  lr.d t0, (a0)
  and t0, t0, a1
  sc.d t1, t0, (a0)
ok:
  beqz t1, success
retry_cond:
  bnez a2, retry
retry_zero:
  li a1, 0
retry:
  j .Lretry
success:
  ret
.size retry_clear, .-retry_clear
# FDATA: 0 [unknown] 0 1 retry_clear 0 0 80
# FDATA: 1 retry_clear #ok# 1 retry_clear #success# 0 80
# FDATA: 1 retry_clear #ok# 1 retry_clear #retry_cond# 0 20
# FDATA: 1 retry_clear #retry_cond# 1 retry_clear #retry# 5 10
# FDATA: 1 retry_clear #retry_cond# 1 retry_clear #retry_zero# 0 10
# FDATA: 1 retry_clear #retry# 1 retry_clear 0 0 20

# An unrelated function in the same binary can still be converted.
.globl plain_clear
.type plain_clear, @function
plain_clear:
# CHECK-LABEL: <plain_clear>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a1, a0
  bnez a0, plain_done
plain_zero:
  li a1, 0
plain_done:
  ret
.size plain_clear, .-plain_clear
# FDATA: 0 [unknown] 0 1 plain_clear 0 0 100
# FDATA: 1 plain_clear 0 1 plain_clear #plain_done# 20 50
# FDATA: 1 plain_clear 0 1 plain_clear #plain_zero# 0 50
