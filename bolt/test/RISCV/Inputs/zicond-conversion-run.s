# Check 19 calls over 4096 inputs, including zero and RV64 boundary values.
# Fail on a wrong result or a clobbered input register.
.attribute arch, "rv64i2p1_c2p0_zicond1p0"
.text
.option norvc
.globl zicond_test
.type zicond_test, @function
zicond_test:
  li s0, 0
  li s1, 0x123456789abcdef
.Lloop:
  slli t0, s1, 13
  xor s1, s1, t0
  srli t0, s1, 7
  xor s1, s1, t0
  slli t0, s1, 17
  xor s1, s1, t0
  mv s3, s1
  li t0, 8
  bgeu s0, t0, .Lrandom
  la t0, .Lvalues
  slli t1, s0, 3
  add t0, t0, t1
  ld s3, 0(t0)
.Lrandom:
  not s4, s3
  andi s2, s0, 3
  beqz s2, .Lcondition
  mv s2, s1
.Lcondition:

  # s2 is the condition, s3 the old destination and s4 the move source.
  .macro check name, keep, src, dst=a1
    mv a0, s2
    mv a1, s3
    mv a2, s4
    call \name
    mv t1, \src
    \keep s2, 1f
    li t1, 0
1:
    bne \dst, t1, .Lfail
    .ifc \dst,a1
      bne a0, s2, .Lfail
    .else
      bne a1, s3, .Lfail
    .endif
    bne a2, s4, .Lfail
  .endm

  check clear_eq, bnez, s3
  check clear_ne, beqz, s3
  check clear_eq_taken, bnez, s3
  check clear_ne_taken, beqz, s3
  check clear_swapped, bnez, s3
  check clear_compressed, bnez, s3
  check clear_alias, beqz, s2, a0
  check clear_with_cfi, bnez, s3
  check select_eq, bnez, s4
  check select_ne, beqz, s4
  check select_compressed, bnez, s4
  check select_alias_dest, bnez, s4, a0
  check select_alias_src, bnez, s2
  check select_zero_fallthrough, bnez, s4
  check keep_predictable, beqz, s3

  # The transformed region shares its join with another path.
  mv a0, s2
  mv a1, s3
  li a3, 1
  call shared_join
  mv t1, s3
  bnez s2, .Lshared_expected
  li t1, 0
.Lshared_expected:
  addi t1, t1, 1
  bne a1, t1, .Lfail
  mv a0, s2
  mv a1, s3
  li a3, 0
  call shared_join
  li t1, 5
  bne a1, t1, .Lfail

  # Both original entries of the rejected multi-entry function must work.
  mv a0, s2
  mv a1, s3
  call keep_external_entry
  mv t1, s3
  bnez s2, .Lexternal_expected
  li t1, 0
.Lexternal_expected:
  bne a1, t1, .Lfail
  mv a0, s2
  mv a1, s3
  call keep_external_entry_alt
  bnez a1, .Lfail

  addi s0, s0, 1
  li t0, 4096
  bltu s0, t0, .Lloop
  li a0, 0
  j .Lexit
.Lfail:
  li a0, 1
.Lexit:
  li a7, 93
  ecall
  unimp
.size zicond_test, .-zicond_test
.section .rodata
.p2align 3
.Lvalues:
  .dword 0, 1, -1, 0x7fffffffffffffff, 0x8000000000000000
  .dword 0x100000000, 0xffffffff, 0xffffffff00000000
