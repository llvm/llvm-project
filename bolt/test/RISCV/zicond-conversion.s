# REQUIRES: system-linux

# RUN: llvm-mc -triple=riscv64 -mattr=+c,+zicond -filetype=obj %s -o %t.o
# RUN: llvm-mc -triple=riscv64 -mattr=+c,+zicond -filetype=obj \
# RUN:   %S/Inputs/zicond-conversion-run.s -o %t.driver.o
# RUN: link_fdata %s %t.o %t.fdata --nmtool=llvm-nm
# RUN: llvm-strip --strip-unneeded %t.o %t.driver.o
# RUN: ld.lld --emit-relocs %t.o %t.driver.o -o %t.exe
# RUN: %if riscv-zicond-exec %{ %run_zicond %t.exe %}
# RUN: llvm-bolt %t.exe -o %t.bolt --data=%t.fdata --lite=0 \
# RUN:   --riscv-zicond-conversion --verify-cfg | FileCheck %s --check-prefix=STATS
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+zicond %t.bolt | FileCheck %s
# RUN: %if riscv-zicond-exec %{ %run_zicond %t.bolt %}

# RUN: llvm-bolt %t.exe -o %t.disabled --data=%t.fdata --lite=0
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+zicond %t.disabled \
# RUN:   | FileCheck %s --check-prefix=UNCHANGED --implicit-check-not=czero
# RUN: llvm-bolt %t.exe -o %t.noprofile --lite=0 --riscv-zicond-conversion \
# RUN:   | FileCheck %s --check-prefix=NONE
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+zicond %t.noprofile \
# RUN:   | FileCheck %s --check-prefix=UNCHANGED --implicit-check-not=czero
# RUN: llvm-bolt %t.exe -o %t.threshold --data=%t.fdata --lite=0 \
# RUN:   --riscv-zicond-conversion --riscv-zicond-conversion-misprediction-threshold=100 \
# RUN:   | FileCheck %s --check-prefix=NONE
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+zicond %t.threshold \
# RUN:   | FileCheck %s --check-prefix=UNCHANGED --implicit-check-not=czero
# RUN: llvm-bolt %t.exe -o %t.all --data=%t.fdata --lite=0 \
# RUN:   --riscv-zicond-conversion --riscv-zicond-conversion-misprediction-threshold=0 \
# RUN:   --verify-cfg | FileCheck %s --check-prefix=ALL
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+zicond \
# RUN:   --disassemble-symbols=keep_predictable %t.all | FileCheck %s --check-prefix=PREDICTABLE
# RUN: %if riscv-zicond-exec %{ %run_zicond %t.all %}

# RUN: llvm-mc -triple=riscv64 -mattr=+c -defsym=NO_ZICOND=1 -filetype=obj %s -o %t.noext.o
# RUN: llvm-strip --strip-unneeded %t.noext.o
# RUN: ld.lld --emit-relocs %t.noext.o -o %t.noext
# RUN: llvm-bolt %t.noext -o %t.noext.bolt --data=%t.fdata --lite=0 \
# RUN:   --riscv-zicond-conversion | FileCheck %s --check-prefix=NOEXT
# RUN: llvm-objdump -d --no-show-raw-insn --mattr=+zicond %t.noext.bolt \
# RUN:   | FileCheck %s --check-prefix=UNCHANGED --implicit-check-not=czero

# STATS: RISC-V Zicond conversion: converted 15 regions with dynamic execution count 1450
# ALL: RISC-V Zicond conversion: converted 16 regions with dynamic execution count 1550
# NONE: RISC-V Zicond conversion: converted 0 regions
# NOEXT: skipping RISC-V Zicond conversion: requires RV64 with Zicond
# UNCHANGED: file format elf64-littleriscv
# PREDICTABLE-LABEL: <keep_predictable>:
# PREDICTABLE: czero.nez a1, a1, a0

# This test uses synthetic edge counts to cover both directions and compressed
# forms. A zero misprediction threshold is an explicit opt-in for count-only
# profiles; it does not bypass ISA or semantic checks.
.ifdef NO_ZICOND
.attribute arch, "rv64i2p1_c2p0"
.else
.attribute arch, "rv64i2p1_c2p0_zicond1p0"
.endif
.text
.option norvc
.globl _start
.type _start, @function
_start:
  .reloc _start, R_RISCV_NONE
  .ifndef NO_ZICOND
  call zicond_test
  .endif
  li a0, 0
  li a7, 93
  ecall
  unimp
.size _start, .-_start

# Equality at the default 5% threshold qualifies.
.globl clear_eq
.type clear_eq, @function
.p2align 2
clear_eq:
# FDATA: 0 [unknown] 0 1 clear_eq 0 0 100
# CHECK-LABEL: <clear_eq>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_eq_branch:
  bnez a0, clear_eq_join
clear_eq_fall:
  li a1, 0
clear_eq_join:
  ret
.size clear_eq, .-clear_eq
# FDATA: 1 clear_eq #clear_eq_branch# 1 clear_eq #clear_eq_join# 5 50
# FDATA: 1 clear_eq #clear_eq_branch# 1 clear_eq #clear_eq_fall# 0 50

.globl clear_ne
.type clear_ne, @function
.p2align 2
clear_ne:
# FDATA: 0 [unknown] 0 1 clear_ne 0 0 100
# CHECK-LABEL: <clear_ne>:
# CHECK-NEXT: {{.*}}czero.nez a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_ne_branch:
  beqz a0, clear_ne_join
clear_ne_fall:
  li a1, 0
clear_ne_join:
  ret
.size clear_ne, .-clear_ne
# FDATA: 1 clear_ne #clear_ne_branch# 1 clear_ne #clear_ne_join# 20 50
# FDATA: 1 clear_ne #clear_ne_branch# 1 clear_ne #clear_ne_fall# 0 50

.globl clear_eq_taken
.type clear_eq_taken, @function
.p2align 2
clear_eq_taken:
# FDATA: 0 [unknown] 0 1 clear_eq_taken 0 0 100
# CHECK-LABEL: <clear_eq_taken>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_eq_taken_branch:
  beqz a0, clear_eq_taken_zero
clear_eq_taken_fall:
  j clear_eq_taken_join
clear_eq_taken_zero:
  li a1, 0
clear_eq_taken_join:
  ret
.size clear_eq_taken, .-clear_eq_taken
# FDATA: 1 clear_eq_taken #clear_eq_taken_branch# 1 clear_eq_taken #clear_eq_taken_zero# 20 50
# FDATA: 1 clear_eq_taken #clear_eq_taken_branch# 1 clear_eq_taken #clear_eq_taken_fall# 0 50

.globl clear_ne_taken
.type clear_ne_taken, @function
.p2align 2
clear_ne_taken:
# FDATA: 0 [unknown] 0 1 clear_ne_taken 0 0 100
# CHECK-LABEL: <clear_ne_taken>:
# CHECK-NEXT: {{.*}}czero.nez a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_ne_taken_branch:
  bnez a0, clear_ne_taken_zero
clear_ne_taken_fall:
  j clear_ne_taken_join
clear_ne_taken_zero:
  li a1, 0
clear_ne_taken_join:
  ret
.size clear_ne_taken, .-clear_ne_taken
# FDATA: 1 clear_ne_taken #clear_ne_taken_branch# 1 clear_ne_taken #clear_ne_taken_zero# 20 50
# FDATA: 1 clear_ne_taken #clear_ne_taken_branch# 1 clear_ne_taken #clear_ne_taken_fall# 0 50

.globl clear_swapped
.type clear_swapped, @function
.p2align 2
clear_swapped:
# FDATA: 0 [unknown] 0 1 clear_swapped 0 0 100
# CHECK-LABEL: <clear_swapped>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_swapped_branch:
  bne zero, a0, clear_swapped_join
clear_swapped_fall:
  li a1, 0
clear_swapped_join:
  ret
.size clear_swapped, .-clear_swapped
# FDATA: 1 clear_swapped #clear_swapped_branch# 1 clear_swapped #clear_swapped_join# 20 50
# FDATA: 1 clear_swapped #clear_swapped_branch# 1 clear_swapped #clear_swapped_fall# 0 50

.globl clear_compressed
.type clear_compressed, @function
.p2align 2
clear_compressed:
  .option push
  .option rvc
# FDATA: 0 [unknown] 0 1 clear_compressed 0 0 100
# CHECK-LABEL: <clear_compressed>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_compressed_branch:
  c.bnez a0, clear_compressed_join
clear_compressed_fall:
  c.li a1, 0
clear_compressed_join:
  ret
  .option pop
.size clear_compressed, .-clear_compressed
# FDATA: 1 clear_compressed #clear_compressed_branch# 1 clear_compressed #clear_compressed_join# 20 50
# FDATA: 1 clear_compressed #clear_compressed_branch# 1 clear_compressed #clear_compressed_fall# 0 50

.globl clear_alias
.type clear_alias, @function
.p2align 2
clear_alias:
# FDATA: 0 [unknown] 0 1 clear_alias 0 0 100
# CHECK-LABEL: <clear_alias>:
# CHECK-NEXT: {{.*}}czero.nez a0, a0, a0
# CHECK-NEXT: {{.*}}ret
clear_alias_branch:
  beqz a0, clear_alias_join
clear_alias_fall:
  li a0, 0
clear_alias_join:
  ret
.size clear_alias, .-clear_alias
# FDATA: 1 clear_alias #clear_alias_branch# 1 clear_alias #clear_alias_join# 20 50
# FDATA: 1 clear_alias #clear_alias_branch# 1 clear_alias #clear_alias_fall# 0 50

.globl clear_with_cfi
.type clear_with_cfi, @function
.p2align 2
clear_with_cfi:
  .cfi_startproc
# FDATA: 0 [unknown] 0 1 clear_with_cfi 0 0 100
# CHECK-LABEL: <clear_with_cfi>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a1, a0
# CHECK-NEXT: {{.*}}ret
clear_with_cfi_branch:
  bnez a0, clear_with_cfi_join
clear_with_cfi_fall:
  li a1, 0
clear_with_cfi_join:
  ret
  .cfi_endproc
.size clear_with_cfi, .-clear_with_cfi
# FDATA: 1 clear_with_cfi #clear_with_cfi_branch# 1 clear_with_cfi #clear_with_cfi_join# 20 50
# FDATA: 1 clear_with_cfi #clear_with_cfi_branch# 1 clear_with_cfi #clear_with_cfi_fall# 0 50

.globl select_eq
.type select_eq, @function
.p2align 2
select_eq:
# FDATA: 0 [unknown] 0 1 select_eq 0 0 100
# CHECK-LABEL: <select_eq>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a2, a0
# CHECK-NEXT: {{.*}}ret
select_eq_branch:
  beqz a0, select_eq_zero
select_eq_fall:
  mv a1, a2
  j select_eq_join
select_eq_zero:
  li a1, 0
select_eq_join:
  ret
.size select_eq, .-select_eq
# FDATA: 1 select_eq #select_eq_branch# 1 select_eq #select_eq_zero# 20 50
# FDATA: 1 select_eq #select_eq_branch# 1 select_eq #select_eq_fall# 0 50

.globl select_ne
.type select_ne, @function
.p2align 2
select_ne:
# FDATA: 0 [unknown] 0 1 select_ne 0 0 100
# CHECK-LABEL: <select_ne>:
# CHECK-NEXT: {{.*}}czero.nez a1, a2, a0
# CHECK-NEXT: {{.*}}ret
select_ne_branch:
  bnez a0, select_ne_zero
select_ne_fall:
  mv a1, a2
  j select_ne_join
select_ne_zero:
  li a1, 0
select_ne_join:
  ret
.size select_ne, .-select_ne
# FDATA: 1 select_ne #select_ne_branch# 1 select_ne #select_ne_zero# 20 50
# FDATA: 1 select_ne #select_ne_branch# 1 select_ne #select_ne_fall# 0 50

.globl select_compressed
.type select_compressed, @function
.p2align 2
select_compressed:
  .option push
  .option rvc
# FDATA: 0 [unknown] 0 1 select_compressed 0 0 100
# CHECK-LABEL: <select_compressed>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a2, a0
# CHECK-NEXT: {{.*}}ret
select_compressed_branch:
  c.beqz a0, select_compressed_zero
select_compressed_fall:
  c.mv a1, a2
  j select_compressed_join
select_compressed_zero:
  c.li a1, 0
select_compressed_join:
  ret
  .option pop
.size select_compressed, .-select_compressed
# FDATA: 1 select_compressed #select_compressed_branch# 1 select_compressed #select_compressed_zero# 20 50
# FDATA: 1 select_compressed #select_compressed_branch# 1 select_compressed #select_compressed_fall# 0 50

.globl select_alias_dest
.type select_alias_dest, @function
.p2align 2
select_alias_dest:
# FDATA: 0 [unknown] 0 1 select_alias_dest 0 0 100
# CHECK-LABEL: <select_alias_dest>:
# CHECK-NEXT: {{.*}}czero.eqz a0, a2, a0
# CHECK-NEXT: {{.*}}ret
select_alias_dest_branch:
  beqz a0, select_alias_dest_zero
select_alias_dest_fall:
  mv a0, a2
  j select_alias_dest_join
select_alias_dest_zero:
  li a0, 0
select_alias_dest_join:
  ret
.size select_alias_dest, .-select_alias_dest
# FDATA: 1 select_alias_dest #select_alias_dest_branch# 1 select_alias_dest #select_alias_dest_zero# 20 50
# FDATA: 1 select_alias_dest #select_alias_dest_branch# 1 select_alias_dest #select_alias_dest_fall# 0 50

.globl select_alias_src
.type select_alias_src, @function
.p2align 2
select_alias_src:
# FDATA: 0 [unknown] 0 1 select_alias_src 0 0 100
# CHECK-LABEL: <select_alias_src>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a0, a0
# CHECK-NEXT: {{.*}}ret
select_alias_src_branch:
  beqz a0, select_alias_src_zero
select_alias_src_fall:
  mv a1, a0
  j select_alias_src_join
select_alias_src_zero:
  li a1, 0
select_alias_src_join:
  ret
.size select_alias_src, .-select_alias_src
# FDATA: 1 select_alias_src #select_alias_src_branch# 1 select_alias_src #select_alias_src_zero# 20 50
# FDATA: 1 select_alias_src #select_alias_src_branch# 1 select_alias_src #select_alias_src_fall# 0 50

.globl select_zero_fallthrough
.type select_zero_fallthrough, @function
.p2align 2
select_zero_fallthrough:
# FDATA: 0 [unknown] 0 1 select_zero_fallthrough 0 0 100
# CHECK-LABEL: <select_zero_fallthrough>:
# CHECK-NEXT: {{.*}}czero.eqz a1, a2, a0
# CHECK-NEXT: {{.*}}ret
select_zero_fallthrough_branch:
  bnez a0, select_zero_fallthrough_zero
select_zero_fallthrough_fall:
  li a1, 0
  j select_zero_fallthrough_join
select_zero_fallthrough_zero:
  mv a1, a2
select_zero_fallthrough_join:
  ret
.size select_zero_fallthrough, .-select_zero_fallthrough
# FDATA: 1 select_zero_fallthrough #select_zero_fallthrough_branch# 1 select_zero_fallthrough #select_zero_fallthrough_zero# 20 50
# FDATA: 1 select_zero_fallthrough #select_zero_fallthrough_branch# 1 select_zero_fallthrough #select_zero_fallthrough_fall# 0 50

.globl keep_move
.type keep_move, @function
.p2align 2
keep_move:
# FDATA: 0 [unknown] 0 1 keep_move 0 0 100
# CHECK-LABEL: <keep_move>:
# CHECK-NOT: czero.
# CHECK: ret
keep_move_branch:
  beqz a0, keep_move_join
keep_move_fall:
  mv a1, a2
keep_move_join:
  ret
.size keep_move, .-keep_move
# FDATA: 1 keep_move #keep_move_branch# 1 keep_move #keep_move_join# 20 50
# FDATA: 1 keep_move #keep_move_branch# 1 keep_move #keep_move_fall# 0 50

.globl keep_constant
.type keep_constant, @function
.p2align 2
keep_constant:
# FDATA: 0 [unknown] 0 1 keep_constant 0 0 100
# CHECK-LABEL: <keep_constant>:
# CHECK-NOT: czero.
# CHECK: ret
keep_constant_branch:
  beqz a0, keep_constant_join
keep_constant_fall:
  li a1, 1
keep_constant_join:
  ret
.size keep_constant, .-keep_constant
# FDATA: 1 keep_constant #keep_constant_branch# 1 keep_constant #keep_constant_join# 20 50
# FDATA: 1 keep_constant #keep_constant_branch# 1 keep_constant #keep_constant_fall# 0 50

.globl keep_load
.type keep_load, @function
.p2align 2
keep_load:
# FDATA: 0 [unknown] 0 1 keep_load 0 0 100
# CHECK-LABEL: <keep_load>:
# CHECK-NOT: czero.
# CHECK: ret
keep_load_branch:
  beqz a0, keep_load_join
keep_load_fall:
  ld a1, 0(a2)
keep_load_join:
  ret
.size keep_load, .-keep_load
# FDATA: 1 keep_load #keep_load_branch# 1 keep_load #keep_load_join# 20 50
# FDATA: 1 keep_load #keep_load_branch# 1 keep_load #keep_load_fall# 0 50

.globl keep_store
.type keep_store, @function
.p2align 2
keep_store:
# FDATA: 0 [unknown] 0 1 keep_store 0 0 100
# CHECK-LABEL: <keep_store>:
# CHECK-NOT: czero.
# CHECK: ret
keep_store_branch:
  beqz a0, keep_store_join
keep_store_fall:
  sd a1, 0(a2)
keep_store_join:
  ret
.size keep_store, .-keep_store
# FDATA: 1 keep_store #keep_store_branch# 1 keep_store #keep_store_join# 20 50
# FDATA: 1 keep_store #keep_store_branch# 1 keep_store #keep_store_fall# 0 50

.globl keep_multi
.type keep_multi, @function
.p2align 2
keep_multi:
# FDATA: 0 [unknown] 0 1 keep_multi 0 0 100
# CHECK-LABEL: <keep_multi>:
# CHECK-NOT: czero.
# CHECK: ret
keep_multi_branch:
  beqz a0, keep_multi_join
keep_multi_fall:
  li a1, 0
  addi a2, a2, 1
keep_multi_join:
  ret
.size keep_multi, .-keep_multi
# FDATA: 1 keep_multi #keep_multi_branch# 1 keep_multi #keep_multi_join# 20 50
# FDATA: 1 keep_multi #keep_multi_branch# 1 keep_multi #keep_multi_fall# 0 50

.globl keep_word
.type keep_word, @function
.p2align 2
keep_word:
# FDATA: 0 [unknown] 0 1 keep_word 0 0 100
# CHECK-LABEL: <keep_word>:
# CHECK-NOT: czero.
# CHECK: ret
keep_word_branch:
  beqz a0, keep_word_join
keep_word_fall:
  addiw a1, a2, 0
keep_word_join:
  ret
.size keep_word, .-keep_word
# FDATA: 1 keep_word #keep_word_branch# 1 keep_word #keep_word_join# 20 50
# FDATA: 1 keep_word #keep_word_branch# 1 keep_word #keep_word_fall# 0 50

.globl keep_compare
.type keep_compare, @function
.p2align 2
keep_compare:
# FDATA: 0 [unknown] 0 1 keep_compare 0 0 100
# CHECK-LABEL: <keep_compare>:
# CHECK-NOT: czero.
# CHECK: ret
keep_compare_branch:
  beq a0, a2, keep_compare_join
keep_compare_fall:
  li a1, 0
keep_compare_join:
  ret
.size keep_compare, .-keep_compare
# FDATA: 1 keep_compare #keep_compare_branch# 1 keep_compare #keep_compare_join# 20 50
# FDATA: 1 keep_compare #keep_compare_branch# 1 keep_compare #keep_compare_fall# 0 50

.globl keep_signed
.type keep_signed, @function
.p2align 2
keep_signed:
# FDATA: 0 [unknown] 0 1 keep_signed 0 0 100
# CHECK-LABEL: <keep_signed>:
# CHECK-NOT: czero.
# CHECK: ret
keep_signed_branch:
  bgez a0, keep_signed_join
keep_signed_fall:
  li a1, 0
keep_signed_join:
  ret
.size keep_signed, .-keep_signed
# FDATA: 1 keep_signed #keep_signed_branch# 1 keep_signed #keep_signed_join# 20 50
# FDATA: 1 keep_signed #keep_signed_branch# 1 keep_signed #keep_signed_fall# 0 50

.globl keep_sp
.type keep_sp, @function
.p2align 2
keep_sp:
# FDATA: 0 [unknown] 0 1 keep_sp 0 0 100
# CHECK-LABEL: <keep_sp>:
# CHECK-NOT: czero.
# CHECK: ret
keep_sp_branch:
  beqz a0, keep_sp_join
keep_sp_fall:
  li sp, 0
keep_sp_join:
  ret
.size keep_sp, .-keep_sp
# FDATA: 1 keep_sp #keep_sp_branch# 1 keep_sp #keep_sp_join# 20 50
# FDATA: 1 keep_sp #keep_sp_branch# 1 keep_sp #keep_sp_fall# 0 50

.globl keep_ra
.type keep_ra, @function
.p2align 2
keep_ra:
# FDATA: 0 [unknown] 0 1 keep_ra 0 0 100
# CHECK-LABEL: <keep_ra>:
# CHECK-NOT: czero.
# CHECK: ret
keep_ra_branch:
  beqz a0, keep_ra_join
keep_ra_fall:
  li ra, 0
keep_ra_join:
  ret
.size keep_ra, .-keep_ra
# FDATA: 1 keep_ra #keep_ra_branch# 1 keep_ra #keep_ra_join# 20 50
# FDATA: 1 keep_ra #keep_ra_branch# 1 keep_ra #keep_ra_fall# 0 50

.globl keep_fp
.type keep_fp, @function
.p2align 2
keep_fp:
# FDATA: 0 [unknown] 0 1 keep_fp 0 0 100
# CHECK-LABEL: <keep_fp>:
# CHECK-NOT: czero.
# CHECK: ret
keep_fp_branch:
  beqz a0, keep_fp_join
keep_fp_fall:
  li s0, 0
keep_fp_join:
  ret
.size keep_fp, .-keep_fp
# FDATA: 1 keep_fp #keep_fp_branch# 1 keep_fp #keep_fp_join# 20 50
# FDATA: 1 keep_fp #keep_fp_branch# 1 keep_fp #keep_fp_fall# 0 50

.globl keep_cfi
.type keep_cfi, @function
.p2align 2
keep_cfi:
  .cfi_startproc
# FDATA: 0 [unknown] 0 1 keep_cfi 0 0 100
# CHECK-LABEL: <keep_cfi>:
# CHECK-NOT: czero.
# CHECK: ret
keep_cfi_branch:
  beqz a0, keep_cfi_join
keep_cfi_fall:
  li a1, 0
  .cfi_same_value s1
keep_cfi_join:
  ret
  .cfi_endproc
.size keep_cfi, .-keep_cfi
# FDATA: 1 keep_cfi #keep_cfi_branch# 1 keep_cfi #keep_cfi_join# 20 50
# FDATA: 1 keep_cfi #keep_cfi_branch# 1 keep_cfi #keep_cfi_fall# 0 50

.globl keep_dest_mismatch
.type keep_dest_mismatch, @function
.p2align 2
keep_dest_mismatch:
# FDATA: 0 [unknown] 0 1 keep_dest_mismatch 0 0 100
# CHECK-LABEL: <keep_dest_mismatch>:
# CHECK-NOT: czero.
# CHECK: ret
keep_dest_mismatch_branch:
  beqz a0, keep_dest_mismatch_zero
keep_dest_mismatch_fall:
  mv a2, a3
  j keep_dest_mismatch_join
keep_dest_mismatch_zero:
  li a1, 0
keep_dest_mismatch_join:
  ret
.size keep_dest_mismatch, .-keep_dest_mismatch
# FDATA: 1 keep_dest_mismatch #keep_dest_mismatch_branch# 1 keep_dest_mismatch #keep_dest_mismatch_zero# 20 50
# FDATA: 1 keep_dest_mismatch #keep_dest_mismatch_branch# 1 keep_dest_mismatch #keep_dest_mismatch_fall# 0 50

.globl keep_predictable
.type keep_predictable, @function
.p2align 2
keep_predictable:
# FDATA: 0 [unknown] 0 1 keep_predictable 0 0 100
# CHECK-LABEL: <keep_predictable>:
# CHECK-NOT: czero.
# CHECK: ret
keep_predictable_branch:
  beqz a0, keep_predictable_join
keep_predictable_fall:
  li a1, 0
keep_predictable_join:
  ret
.size keep_predictable, .-keep_predictable
# FDATA: 1 keep_predictable #keep_predictable_branch# 1 keep_predictable #keep_predictable_join# 0 50
# FDATA: 1 keep_predictable #keep_predictable_branch# 1 keep_predictable #keep_predictable_fall# 0 50

.globl keep_cold
.type keep_cold, @function
.p2align 2
keep_cold:
# FDATA: 0 [unknown] 0 1 keep_cold 0 0 0
# CHECK-LABEL: <keep_cold>:
# CHECK-NOT: czero.
# CHECK: ret
keep_cold_branch:
  beqz a0, keep_cold_join
keep_cold_fall:
  li a1, 0
keep_cold_join:
  ret
.size keep_cold, .-keep_cold
# FDATA: 1 keep_cold #keep_cold_branch# 1 keep_cold #keep_cold_join# 0 0
# FDATA: 1 keep_cold #keep_cold_branch# 1 keep_cold #keep_cold_fall# 0 0

# A shared arm must not be deleted: it can also be entered from the other path.
.globl keep_shared_arm
.type keep_shared_arm, @function
.p2align 2
keep_shared_arm:
# CHECK-LABEL: <keep_shared_arm>:
# CHECK-NOT: czero.
# CHECK: ret
keep_shared_arm_branch:
  beqz a0, keep_shared_arm_zero
keep_shared_arm_other:
  beqz a2, keep_shared_arm_zero
  j keep_shared_arm_join
keep_shared_arm_zero:
  li a1, 0
keep_shared_arm_join:
  ret
.size keep_shared_arm, .-keep_shared_arm
# FDATA: 0 [unknown] 0 1 keep_shared_arm 0 0 100
# FDATA: 1 keep_shared_arm #keep_shared_arm_branch# 1 keep_shared_arm #keep_shared_arm_zero# 20 50
# FDATA: 1 keep_shared_arm #keep_shared_arm_branch# 1 keep_shared_arm #keep_shared_arm_other# 0 50
# FDATA: 1 keep_shared_arm #keep_shared_arm_other# 1 keep_shared_arm #keep_shared_arm_zero# 10 25

# A shared join can be kept in place, with its other incoming edges intact.
.globl shared_join
.type shared_join, @function
.p2align 2
shared_join:
# CHECK-LABEL: <shared_join>:
# CHECK: czero.eqz a1, a1, a0
# CHECK-NEXT: {{.*}}addi a1, a1, 0x1
# CHECK-NEXT: {{.*}}ret
shared_join_entry:
  beqz a3, shared_join_other
shared_join_head:
  bnez a0, shared_join_join
shared_join_zero:
  li a1, 0
shared_join_join:
  addi a1, a1, 1
  ret
shared_join_other:
  li a1, 4
  j shared_join_join
.size shared_join, .-shared_join
# FDATA: 0 [unknown] 0 1 shared_join 0 0 100
# FDATA: 1 shared_join #shared_join_entry# 1 shared_join #shared_join_other# 0 50
# FDATA: 1 shared_join #shared_join_entry# 1 shared_join #shared_join_head# 0 50
# FDATA: 1 shared_join #shared_join_head# 1 shared_join #shared_join_join# 10 25
# FDATA: 1 shared_join #shared_join_head# 1 shared_join #shared_join_zero# 0 25

# The alternate entry is externally referenced and must remain reachable.
.globl keep_external_entry
.type keep_external_entry, @function
.p2align 2
keep_external_entry:
# CHECK-LABEL: <keep_external_entry{{(_alt)?}}>:
# CHECK-NOT: czero.
# CHECK: ret
keep_external_entry_branch:
  bnez a0, keep_external_entry_join
.globl keep_external_entry_alt
keep_external_entry_alt:
  li a1, 0
keep_external_entry_join:
  ret
.size keep_external_entry, .-keep_external_entry
# FDATA: 0 [unknown] 0 1 keep_external_entry 0 0 100
# FDATA: 1 keep_external_entry #keep_external_entry_branch# 1 keep_external_entry #keep_external_entry_join# 20 50
# FDATA: 1 keep_external_entry #keep_external_entry_branch# 1 keep_external_entry #keep_external_entry_alt# 0 50
.data
.p2align 3
  .dword keep_external_entry_alt
